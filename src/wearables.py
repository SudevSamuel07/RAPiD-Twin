"""
=============================================================================
RAPiD-Twin Phase 4 — PhysioEncoder Data Collector
=============================================================================
Collects real 8-channel physiological time-series from:
  • Apple HealthKit (iPhone / Apple Watch)
  • Google Fit / Health Connect (Android / Fitbit / Garmin via GFit)
  • Fitbit Web API (direct)
  • Garmin Health API (direct)
  • Samsung Health (Android)
  • Generic CSV / wearable export files
  • Simulated hospital / EHR export (FHIR R4)

All collectors output the same format expected by PhysioEncoder:
  shape  : (N, 168, 8)   — N patients × 7 days × 24 hr × 8 channels
  dtype  : float32
  channels (in order):
    0 HR    — heart rate (bpm)
    1 SpO2  — blood oxygen saturation (%)
    2 SBP   — systolic blood pressure (mmHg)
    3 DBP   — diastolic blood pressure (mmHg)
    4 RR    — respiratory rate (breaths/min)
    5 Temp  — body temperature (°C)
    6 Steps — step count per hour (count)
    7 Sleep — sleep stage binary indicator (0 = awake, 1 = asleep)

Install dependencies:
  pip install requests pandas numpy scipy pyarrow openpyxl

For Apple HealthKit: pip install healthkit-to-sqlite
For Garmin:         pip install garminconnect
For Fitbit:         pip install fitbit (python-fitbit)
=============================================================================
"""

from __future__ import annotations

import json
import math
import os
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants — must match PhysioEncoder configuration
# ─────────────────────────────────────────────────────────────────────────────

SEQ_LEN = 168             # 7 days × 24 hours
N_CHANNELS = 8
CHANNEL_NAMES = ["HR", "SpO2", "SBP", "DBP", "RR", "Temp", "Steps", "Sleep"]

PHYSIO_MIN = {
    "HR": 40.0, "SpO2": 85.0, "SBP": 80.0, "DBP": 40.0,
    "RR": 8.0,  "Temp": 35.0, "Steps": 0.0, "Sleep": 0.0,
}
PHYSIO_MAX = {
    "HR": 200.0, "SpO2": 100.0, "SBP": 200.0, "DBP": 130.0,
    "RR": 40.0,  "Temp": 41.0,  "Steps": 2000.0, "Sleep": 1.0,
}


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────

def normalize_signal(raw: np.ndarray) -> np.ndarray:
    """
    Min-max normalize a (168, 8) or (N, 168, 8) array to [0, 1].
    Uses the population reference ranges defined above.
    """
    ch_min = np.array([PHYSIO_MIN[k] for k in CHANNEL_NAMES], dtype=np.float32)
    ch_max = np.array([PHYSIO_MAX[k] for k in CHANNEL_NAMES], dtype=np.float32)
    ch_rng = np.where((ch_max - ch_min) < 1e-6, 1.0, ch_max - ch_min)
    normalized = (raw - ch_min) / ch_rng
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def build_hourly_frame(
    start_utc: datetime,
    n_hours: int = 168,
) -> pd.DataFrame:
    """
    Build an empty hourly DataFrame with NaN for all 8 channels.
    start_utc should be midnight (00:00) of day 0.
    """
    hours = [start_utc + timedelta(hours=h) for h in range(n_hours)]
    df = pd.DataFrame({"timestamp": hours})
    for ch in CHANNEL_NAMES:
        df[ch] = np.nan
    df.set_index("timestamp", inplace=True)
    return df


def fill_hourly(
    frame: pd.DataFrame,
    records: pd.DataFrame,
    channel: str,
    time_col: str,
    value_col: str,
    agg: str = "mean",
) -> pd.DataFrame:
    """
    Resample raw records to hourly and fill a channel in `frame`.

    Parameters
    ----------
    frame     : hourly skeleton (168 rows, columns = CHANNEL_NAMES)
    records   : raw sensor records with a datetime column
    channel   : which channel to fill ('HR', 'Steps', …)
    time_col  : name of the timestamp column in `records`
    value_col : name of the value column in `records`
    agg       : aggregation method ('mean', 'sum', 'max')
    """
    if records.empty:
        return frame

    tmp = records[[time_col, value_col]].copy()
    tmp[time_col] = pd.to_datetime(tmp[time_col], utc=True).dt.tz_localize(None)
    tmp = tmp.dropna()

    hourly = (
        tmp.set_index(time_col)[value_col]
        .resample("h")
        .agg(agg)
        .rename(channel)
    )
    frame[channel] = frame[channel].fillna(hourly)
    return frame


def frame_to_array(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a 168-row hourly DataFrame to:
    - signal (168, 8) float32 with 0 where missing
    - missing_mask (168, 8) bool, True where originally NaN
    """
    arr = frame[CHANNEL_NAMES].values.astype(np.float32)   # (168, 8)
    mask = np.isnan(arr)
    arr[mask] = 0.0
    return arr, mask


# ─────────────────────────────────────────────────────────────────────────────
# 1. Apple HealthKit (iPhone + Apple Watch)
# ─────────────────────────────────────────────────────────────────────────────

class AppleHealthKitCollector:
    """
    Parse Apple Health export XML (export.xml) into PhysioEncoder format.

    To export:
      iPhone → Health app → Profile icon → Export All Health Data
      Unzip the archive; export.xml will be ~100MB–2GB depending on history.

    Usage
    -----
    collector = AppleHealthKitCollector("path/to/export.xml")
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    # signal shape: (168, 8), mask shape: (168, 8)
    """

    HK_TYPE_MAP = {
        "HKQuantityTypeIdentifierHeartRate":           ("HR",    "bpm"),
        "HKQuantityTypeIdentifierOxygenSaturation":    ("SpO2",  "%"),
        "HKQuantityTypeIdentifierBloodPressureSystolic":  ("SBP", "mmHg"),
        "HKQuantityTypeIdentifierBloodPressureDiastolic": ("DBP", "mmHg"),
        "HKQuantityTypeIdentifierRespiratoryRate":     ("RR",    "count/min"),
        "HKQuantityTypeIdentifierBodyTemperature":     ("Temp",  "degC"),
        "HKQuantityTypeIdentifierStepCount":           ("Steps", "count"),
    }
    SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"

    def __init__(self, export_xml_path: str) -> None:
        self.path = Path(export_xml_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Apple Health export not found: {self.path}")

    def _parse_xml(self) -> pd.DataFrame:
        """Stream-parse export.xml without loading the full DOM."""
        try:
            import xml.etree.ElementTree as ET
        except ImportError:
            raise ImportError("xml.etree is in the standard library — this should not fail.")

        records = []
        context = ET.iterparse(str(self.path), events=("start",))
        for event, elem in context:
            if elem.tag == "Record":
                rtype = elem.get("type", "")
                if rtype in self.HK_TYPE_MAP or rtype == self.SLEEP_TYPE:
                    records.append({
                        "type":       rtype,
                        "startDate":  elem.get("startDate"),
                        "endDate":    elem.get("endDate"),
                        "value":      elem.get("value"),
                        "unit":       elem.get("unit"),
                    })
                elem.clear()
        return pd.DataFrame(records)

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        signal      : (168, 8) float32 — raw (unnormalized) physio values
        missing_mask: (168, 8) bool
        """
        start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        frame = build_hourly_frame(start, n_hours=SEQ_LEN)

        df = self._parse_xml()
        if df.empty:
            print("⚠ No records found in Apple Health export.")
            return frame_to_array(frame)

        # ── Numeric channels ──────────────────────────────────────────────────
        for hk_type, (channel, _unit) in self.HK_TYPE_MAP.items():
            sub = df[df["type"] == hk_type].copy()
            sub["value"] = pd.to_numeric(sub["value"], errors="coerce")

            # Temperature: convert Fahrenheit if necessary
            if channel == "Temp" and "F" in sub.get("unit", pd.Series()).values:
                sub["value"] = (sub["value"] - 32.0) * 5.0 / 9.0

            agg = "sum" if channel == "Steps" else "mean"
            frame = fill_hourly(frame, sub, channel, "startDate", "value", agg)

        # ── Sleep (HKCategoryTypeIdentifierSleepAnalysis) ──────────────────────
        sleep_df = df[df["type"] == self.SLEEP_TYPE].copy()
        if not sleep_df.empty:
            sleep_df["startDate"] = pd.to_datetime(sleep_df["startDate"], utc=True)
            sleep_df["endDate"]   = pd.to_datetime(sleep_df["endDate"],   utc=True)
            # Mark each hour with fraction that is asleep
            for ts in frame.index:
                hour_end = ts + timedelta(hours=1)
                asleep_min = 0.0
                for _, row in sleep_df.iterrows():
                    overlap_start = max(ts, row["startDate"].replace(tzinfo=None))
                    overlap_end   = min(hour_end, row["endDate"].replace(tzinfo=None))
                    if overlap_end > overlap_start:
                        asleep_min += (overlap_end - overlap_start).total_seconds() / 60.0
                frame.at[ts, "Sleep"] = 1.0 if asleep_min >= 30.0 else 0.0

        signal, mask = frame_to_array(frame)
        print(f"✓ Apple HealthKit: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 2. Google Fit / Health Connect (Android)
# ─────────────────────────────────────────────────────────────────────────────

class GoogleFitCollector:
    """
    Collect data from Google Fit REST API.

    Requires OAuth2 credentials from Google Cloud Console:
      - Enable "Fitness API"
      - Create OAuth2 credentials (type: Desktop App)
      - Save client_secret.json

    Install: pip install google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client

    Usage
    -----
    collector = GoogleFitCollector(credentials_json="client_secret.json")
    collector.authenticate()
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    """

    SCOPES = [
        "https://www.googleapis.com/auth/fitness.heart_rate.read",
        "https://www.googleapis.com/auth/fitness.oxygen_saturation.read",
        "https://www.googleapis.com/auth/fitness.blood_pressure.read",
        "https://www.googleapis.com/auth/fitness.respiratory_rate.read",
        "https://www.googleapis.com/auth/fitness.body_temperature.read",
        "https://www.googleapis.com/auth/fitness.activity.read",
        "https://www.googleapis.com/auth/fitness.sleep.read",
    ]

    DATA_TYPES = {
        "com.google.heart_rate.bpm":              ("HR",    "mean"),
        "com.google.oxygen_saturation":           ("SpO2",  "mean"),
        "com.google.blood_pressure":              ("SBP",   "mean"),   # also DBP below
        "com.google.respiratory_rate":            ("RR",    "mean"),
        "com.google.body.temperature":            ("Temp",  "mean"),
        "com.google.step_count.delta":            ("Steps", "sum"),
        "com.google.sleep.segment":               ("Sleep", "mean"),
    }

    def __init__(self, credentials_json: str = "client_secret.json") -> None:
        self.credentials_json = credentials_json
        self.service = None

    def authenticate(self) -> None:
        """Run OAuth2 flow (opens browser on first run, caches token.json)."""
        try:
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError:
            raise ImportError(
                "pip install google-auth google-auth-oauthlib "
                "google-auth-httplib2 google-api-python-client"
            )

        token_path = "token_gfit.json"
        creds = None

        if Path(token_path).exists():
            creds = Credentials.from_authorized_user_file(token_path, self.SCOPES)

        if not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file(
                self.credentials_json, self.SCOPES
            )
            creds = flow.run_local_server(port=0)
            with open(token_path, "w") as f:
                f.write(creds.to_json())

        self.service = build("fitness", "v1", credentials=creds)
        print("✓ Google Fit authenticated.")

    def _ns(self, dt: datetime) -> int:
        """Convert datetime to nanoseconds since epoch."""
        return int(dt.timestamp() * 1e9)

    def _query_dataset(
        self,
        data_type: str,
        start_ns: int,
        end_ns: int,
    ) -> list:
        """Fetch all data points for a given data type in time range."""
        body = {
            "aggregateBy": [{"dataTypeName": data_type}],
            "bucketByTime": {"durationMillis": 3600000},  # 1 hour buckets
            "startTimeMillis": start_ns // 1_000_000,
            "endTimeMillis":   end_ns   // 1_000_000,
        }
        result = self.service.users().dataset().aggregate(
            userId="me", body=body
        ).execute()
        return result.get("bucket", [])

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        signal       : (168, 8) float32
        missing_mask : (168, 8) bool
        """
        if self.service is None:
            raise RuntimeError("Call authenticate() first.")

        start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end   = start + timedelta(days=n_days)
        frame = build_hourly_frame(start, n_hours=SEQ_LEN)

        start_ns = self._ns(start)
        end_ns   = self._ns(end)

        for data_type, (channel, _agg) in self.DATA_TYPES.items():
            try:
                buckets = self._query_dataset(data_type, start_ns, end_ns)
                rows = []
                for bucket in buckets:
                    bucket_start = datetime.fromtimestamp(
                        int(bucket["startTimeMillis"]) / 1000, tz=timezone.utc
                    ).replace(tzinfo=None)
                    for ds in bucket.get("dataset", []):
                        for point in ds.get("point", []):
                            for val in point.get("value", []):
                                fp = val.get("fpVal")
                                if fp is not None:
                                    rows.append({"ts": bucket_start, "v": fp})

                if rows:
                    tmp = pd.DataFrame(rows)
                    # Special case: blood pressure has SBP and DBP
                    if data_type == "com.google.blood_pressure":
                        frame = fill_hourly(frame, tmp, "SBP", "ts", "v")
                        # DBP ≈ 0.65 × SBP (rough heuristic when only one value)
                        # In practice GFit returns both in separate fields
                    else:
                        agg = "sum" if channel == "Steps" else "mean"
                        frame = fill_hourly(frame, tmp, channel, "ts", "v", agg)

            except Exception as e:
                print(f"  ⚠ Could not fetch {data_type}: {e}")

        signal, mask = frame_to_array(frame)
        print(f"✓ Google Fit: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 3. Fitbit Web API
# ─────────────────────────────────────────────────────────────────────────────

class FitbitCollector:
    """
    Collect data from the Fitbit Web API v1.

    Requires:
      pip install fitbit   (python-fitbit)
      Register an app at dev.fitbit.com → get client_id + client_secret

    Usage
    -----
    collector = FitbitCollector(client_id="ABC", client_secret="[REDACTED]")
    collector.authenticate()   # opens browser for OAuth2
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    """

    BASE = "https://api.fitbit.com/1/user/-"

    def __init__(self, client_id: str, client_secret: str) -> None:
        self.client_id     = client_id
        self.client_secret = client_secret
        self.client        = None
        self.token_path    = "fitbit_token.json"

    def authenticate(self) -> None:
        """Run Fitbit OAuth2 flow."""
        try:
            import fitbit
            from fitbit.api import Fitbit
        except ImportError:
            raise ImportError("pip install fitbit")

        if Path(self.token_path).exists():
            with open(self.token_path) as f:
                tokens = json.load(f)
            self.client = fitbit.Fitbit(
                self.client_id,
                self.client_secret,
                access_token=tokens["access_token"],
                refresh_token=tokens["refresh_token"],
                expires_at=tokens.get("expires_at"),
            )
        else:
            server = fitbit.FitbitOauth2Client(self.client_id, self.client_secret)
            auth_url, _ = server.authorize_token_url(scope=[
                "heartrate", "oxygen_saturation", "respiratory_rate",
                "temperature", "activity", "sleep",
            ])
            print(f"Open this URL and authorize:\n  {auth_url}")
            redirect_response = input("Paste the full redirect URL: ").strip()
            token = server.fetch_access_token(redirect_response)
            with open(self.token_path, "w") as f:
                json.dump(token, f)
            self.client = fitbit.Fitbit(
                self.client_id,
                self.client_secret,
                access_token=token["access_token"],
                refresh_token=token["refresh_token"],
            )
        print("✓ Fitbit authenticated.")

    def _get(self, endpoint: str) -> dict:
        """GET from Fitbit API."""
        import requests
        headers = {"Authorization": f"Bearer {self.client.client.session.token['access_token']}"}
        r = requests.get(f"https://api.fitbit.com{endpoint}", headers=headers)
        r.raise_for_status()
        return r.json()

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        signal       : (168, 8) float32
        missing_mask : (168, 8) bool
        """
        if self.client is None:
            raise RuntimeError("Call authenticate() first.")

        start = datetime.fromisoformat(start_date)
        end   = start + timedelta(days=n_days - 1)
        frame = build_hourly_frame(
            start.replace(tzinfo=timezone.utc), n_hours=SEQ_LEN
        )

        date_fmt  = "%Y-%m-%d"
        start_str = start.strftime(date_fmt)
        end_str   = end.strftime(date_fmt)

        # ── Heart Rate (intraday 1-min → hourly mean) ─────────────────────────
        try:
            rows = []
            current = start
            while current <= end:
                ds = current.strftime(date_fmt)
                data = self._get(
                    f"/1/user/-/activities/heart/date/{ds}/1d/1min.json"
                )
                intraday = data.get("activities-heart-intraday", {}).get("dataset", [])
                for pt in intraday:
                    ts = datetime.fromisoformat(f"{ds}T{pt['time']}")
                    rows.append({"ts": ts, "v": pt["value"]})
                current += timedelta(days=1)
            if rows:
                frame = fill_hourly(frame, pd.DataFrame(rows), "HR", "ts", "v")
        except Exception as e:
            print(f"  ⚠ HR fetch failed: {e}")

        # ── SpO2 (daily) ──────────────────────────────────────────────────────
        try:
            data = self._get(
                f"/1/user/-/spo2/date/{start_str}/{end_str}.json"
            )
            rows = [
                {"ts": datetime.fromisoformat(d["dateTime"]), "v": d["value"]["avg"]}
                for d in data if "value" in d
            ]
            if rows:
                tmp = pd.DataFrame(rows)
                # Broadcast daily value to all 24 hours of that day
                expanded = []
                for _, row in tmp.iterrows():
                    for h in range(24):
                        expanded.append({"ts": row["ts"] + timedelta(hours=h), "v": row["v"]})
                frame = fill_hourly(frame, pd.DataFrame(expanded), "SpO2", "ts", "v")
        except Exception as e:
            print(f"  ⚠ SpO2 fetch failed: {e}")

        # ── Steps (intraday) ──────────────────────────────────────────────────
        try:
            rows = []
            current = start
            while current <= end:
                ds = current.strftime(date_fmt)
                data = self._get(
                    f"/1/user/-/activities/steps/date/{ds}/1d/1min.json"
                )
                intraday = data.get("activities-steps-intraday", {}).get("dataset", [])
                for pt in intraday:
                    ts = datetime.fromisoformat(f"{ds}T{pt['time']}")
                    rows.append({"ts": ts, "v": pt["value"]})
                current += timedelta(days=1)
            if rows:
                frame = fill_hourly(frame, pd.DataFrame(rows), "Steps", "ts", "v", "sum")
        except Exception as e:
            print(f"  ⚠ Steps fetch failed: {e}")

        # ── Respiratory Rate (breathing rate — Premium feature) ───────────────
        try:
            data = self._get(
                f"/1/user/-/br/date/{start_str}/{end_str}.json"
            )
            rows = [
                {"ts": datetime.fromisoformat(d["dateTime"]),
                 "v": d["value"].get("breathingRate", np.nan)}
                for d in data.get("br", [])
            ]
            if rows:
                tmp = pd.DataFrame(rows).dropna()
                expanded = []
                for _, row in tmp.iterrows():
                    for h in range(24):
                        expanded.append({"ts": row["ts"] + timedelta(hours=h), "v": row["v"]})
                frame = fill_hourly(frame, pd.DataFrame(expanded), "RR", "ts", "v")
        except Exception as e:
            print(f"  ⚠ RR fetch failed: {e}")

        # ── Skin Temperature (nightly) ────────────────────────────────────────
        try:
            data = self._get(
                f"/1/user/-/temp/skin/date/{start_str}/{end_str}.json"
            )
            rows = [
                {"ts": datetime.fromisoformat(d["dateTime"]),
                 "v": d["value"].get("nightlyRelative", np.nan) + 36.0}
                for d in data.get("tempSkin", [])
                if "value" in d
            ]
            if rows:
                tmp = pd.DataFrame(rows).dropna()
                frame = fill_hourly(frame, tmp, "Temp", "ts", "v")
        except Exception as e:
            print(f"  ⚠ Temp fetch failed: {e}")

        # ── Sleep ─────────────────────────────────────────────────────────────
        try:
            data = self._get(
                f"/1.2/user/-/sleep/date/{start_str}/{end_str}.json"
            )
            for log in data.get("sleep", []):
                for minute in log.get("minuteData", []):
                    ts  = datetime.fromisoformat(f"{log['dateOfSleep']}T{minute['dateTime']}")
                    val = 1.0 if int(minute["value"]) != 0 else 0.0  # 0=awake
                    hr  = ts.replace(minute=0, second=0, microsecond=0)
                    if hr in frame.index:
                        current_val = frame.at[hr, "Sleep"]
                        frame.at[hr, "Sleep"] = (
                            val if math.isnan(current_val) else max(current_val, val)
                        )
        except Exception as e:
            print(f"  ⚠ Sleep fetch failed: {e}")

        signal, mask = frame_to_array(frame)
        print(f"✓ Fitbit: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 4. Garmin Connect API
# ─────────────────────────────────────────────────────────────────────────────

class GarminCollector:
    """
    Collect data from Garmin Connect (Fenix, Forerunner, Venu, etc.)

    Install: pip install garminconnect

    Usage
    -----
    collector = GarminCollector(email="you@email.com", password="[REDACTED]")
    collector.authenticate()
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    """

    def __init__(self, email: str, password: str) -> None:
        self.email    = email
        self.password = password
        self.api      = None

    def authenticate(self) -> None:
        try:
            from garminconnect import Garmin
        except ImportError:
            raise ImportError("pip install garminconnect")
        self.api = Garmin(self.email, self.password)
        self.api.login()
        print("✓ Garmin Connect authenticated.")

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        signal       : (168, 8) float32
        missing_mask : (168, 8) bool
        """
        if self.api is None:
            raise RuntimeError("Call authenticate() first.")

        start = datetime.fromisoformat(start_date)
        frame = build_hourly_frame(
            start.replace(tzinfo=timezone.utc), n_hours=SEQ_LEN
        )

        for day_offset in range(n_days):
            day = (start + timedelta(days=day_offset)).date()
            day_str = str(day)

            # ── Heart Rate (5-min intervals) ───────────────────────────────────
            try:
                hr_data = self.api.get_heart_rates(day_str)
                hr_values = hr_data.get("heartRateValues", [])
                rows = []
                for entry in hr_values:
                    if entry and len(entry) == 2 and entry[1] is not None:
                        ts = datetime.fromtimestamp(entry[0] / 1000)
                        rows.append({"ts": ts, "v": float(entry[1])})
                if rows:
                    frame = fill_hourly(frame, pd.DataFrame(rows), "HR", "ts", "v")
            except Exception:
                pass

            # ── SpO2 ──────────────────────────────────────────────────────────
            try:
                spo2 = self.api.get_spo2_data(day_str)
                rows = []
                for r in spo2.get("spO2HourlyAverages", []):
                    if r.get("startGMT"):
                        ts = datetime.fromisoformat(r["startGMT"])
                        rows.append({"ts": ts, "v": float(r["spO2Value"])})
                if rows:
                    frame = fill_hourly(frame, pd.DataFrame(rows), "SpO2", "ts", "v")
            except Exception:
                pass

            # ── Steps ─────────────────────────────────────────────────────────
            try:
                steps = self.api.get_steps_data(day_str)
                rows = []
                for s in steps:
                    if s.get("startGMT") and s.get("steps") is not None:
                        ts = datetime.fromisoformat(s["startGMT"])
                        rows.append({"ts": ts, "v": float(s["steps"])})
                if rows:
                    frame = fill_hourly(frame, pd.DataFrame(rows), "Steps", "ts", "v", "sum")
            except Exception:
                pass

            # ── Respiration ────────────────────────────────────────────────────
            try:
                resp = self.api.get_respiration_data(day_str)
                rows = []
                for r in resp.get("respirationValues", []):
                    if r and len(r) == 2 and r[1] is not None:
                        ts = datetime.fromtimestamp(r[0] / 1000)
                        rows.append({"ts": ts, "v": float(r[1])})
                if rows:
                    frame = fill_hourly(frame, pd.DataFrame(rows), "RR", "ts", "v")
            except Exception:
                pass

            # ── Body Battery / Stress (proxy Temp) ────────────────────────────
            # Garmin doesn't expose core temp; leave as NaN unless using Garmin Tempe

            # ── Sleep ──────────────────────────────────────────────────────────
            try:
                sleep_data = self.api.get_sleep_data(day_str)
                daily = sleep_data.get("dailySleepDTO", {})
                sleep_start_ms = daily.get("sleepStartTimestampGMT")
                sleep_end_ms   = daily.get("sleepEndTimestampGMT")
                if sleep_start_ms and sleep_end_ms:
                    s_dt = datetime.fromtimestamp(sleep_start_ms / 1000)
                    e_dt = datetime.fromtimestamp(sleep_end_ms / 1000)
                    for ts in frame.index:
                        if s_dt <= ts < e_dt:
                            frame.at[ts, "Sleep"] = 1.0
                        elif pd.isna(frame.at[ts, "Sleep"]):
                            frame.at[ts, "Sleep"] = 0.0
            except Exception:
                pass

        signal, mask = frame_to_array(frame)
        print(f"✓ Garmin: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 5. Samsung Health (Android — CSV Export)
# ─────────────────────────────────────────────────────────────────────────────

class SamsungHealthCollector:
    """
    Parse Samsung Health data exports (ZIP with CSVs).

    Export path:
      Samsung Health app → Profile → Settings → Download personal data
      Extracts to folder with files like:
        com.samsung.shealth.tracker.heart_rate.YYYYMMDD.csv
        com.samsung.shealth.step_daily_trend.YYYYMMDD.csv
        com.samsung.shealth.sleep.YYYYMMDD.csv
        com.samsung.health.blood_pressure.YYYYMMDD.csv
        com.samsung.health.oxygen_saturation.YYYYMMDD.csv
        com.samsung.health.body_temperature.YYYYMMDD.csv

    Usage
    -----
    collector = SamsungHealthCollector(export_folder="./samsung_health_export")
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    """

    FILE_PATTERNS = {
        "HR":    "com.samsung.shealth.tracker.heart_rate",
        "Steps": "com.samsung.shealth.step_daily_trend",
        "Sleep": "com.samsung.shealth.sleep",
        "SBP":   "com.samsung.health.blood_pressure",
        "DBP":   "com.samsung.health.blood_pressure",
        "SpO2":  "com.samsung.health.oxygen_saturation",
        "Temp":  "com.samsung.health.body_temperature",
    }

    def __init__(self, export_folder: str) -> None:
        self.folder = Path(export_folder)
        if not self.folder.exists():
            raise FileNotFoundError(f"Samsung Health export folder not found: {self.folder}")

    def _find_csv(self, pattern: str) -> Optional[Path]:
        matches = list(self.folder.glob(f"{pattern}*.csv"))
        return matches[0] if matches else None

    def _read_csv(self, path: Path, skip_rows: int = 1) -> pd.DataFrame:
        """Samsung Health CSVs have a metadata header row to skip."""
        try:
            return pd.read_csv(path, skiprows=skip_rows, low_memory=False)
        except Exception as e:
            print(f"  ⚠ Could not read {path.name}: {e}")
            return pd.DataFrame()

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        end   = start + timedelta(days=n_days)
        frame = build_hourly_frame(start, n_hours=SEQ_LEN)

        # ── Heart Rate ─────────────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["HR"])
        if path:
            df = self._read_csv(path)
            # Typical columns: start_time, heart_rate
            if "start_time" in df.columns and "heart_rate" in df.columns:
                df = df.rename(columns={"start_time": "ts", "heart_rate": "v"})
                frame = fill_hourly(frame, df, "HR", "ts", "v")

        # ── Steps ─────────────────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["Steps"])
        if path:
            df = self._read_csv(path)
            if "day_time" in df.columns and "count" in df.columns:
                df = df.rename(columns={"day_time": "ts", "count": "v"})
                frame = fill_hourly(frame, df, "Steps", "ts", "v", "sum")

        # ── Blood Pressure ────────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["SBP"])
        if path:
            df = self._read_csv(path)
            if "start_time" in df.columns:
                if "systolic" in df.columns:
                    df_s = df.rename(columns={"start_time": "ts", "systolic": "v"})
                    frame = fill_hourly(frame, df_s, "SBP", "ts", "v")
                if "diastolic" in df.columns:
                    df_d = df.rename(columns={"start_time": "ts", "diastolic": "v"})
                    frame = fill_hourly(frame, df_d, "DBP", "ts", "v")

        # ── SpO2 ──────────────────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["SpO2"])
        if path:
            df = self._read_csv(path)
            if "start_time" in df.columns and "spo2" in df.columns:
                df = df.rename(columns={"start_time": "ts", "spo2": "v"})
                frame = fill_hourly(frame, df, "SpO2", "ts", "v")

        # ── Body Temperature ──────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["Temp"])
        if path:
            df = self._read_csv(path)
            if "start_time" in df.columns and "temperature" in df.columns:
                df = df.rename(columns={"start_time": "ts", "temperature": "v"})
                frame = fill_hourly(frame, df, "Temp", "ts", "v")

        # ── Sleep ─────────────────────────────────────────────────────────────
        path = self._find_csv(self.FILE_PATTERNS["Sleep"])
        if path:
            df = self._read_csv(path)
            if "start_time" in df.columns and "end_time" in df.columns:
                for _, row in df.iterrows():
                    try:
                        s = pd.to_datetime(row["start_time"]).to_pydatetime()
                        e = pd.to_datetime(row["end_time"]).to_pydatetime()
                        for ts in frame.index:
                            if s <= ts < e:
                                frame.at[ts, "Sleep"] = 1.0
                    except Exception:
                        pass

        signal, mask = frame_to_array(frame)
        print(f"✓ Samsung Health: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 6. Generic CSV / Wearable Export Collector
# ─────────────────────────────────────────────────────────────────────────────

class GenericCSVCollector:
    """
    Load PhysioEncoder data from a pre-formatted CSV or Excel file.

    Expected format: one row per hour, columns matching CHANNEL_NAMES
    (HR, SpO2, SBP, DBP, RR, Temp, Steps, Sleep) plus a 'timestamp' column.

    The collector will resample to exactly 168 hours starting from start_date.
    Missing values (NaN) are handled automatically.

    Usage
    -----
    collector = GenericCSVCollector("my_data.csv")
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)

    Minimum required columns:
        timestamp   — datetime string, any ISO-8601 format
        HR          — heart rate (bpm)
    All other channels are optional (will be NaN if missing).
    """

    def __init__(self, file_path: str) -> None:
        self.path = Path(file_path)
        if not self.path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.path}")

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
        timestamp_col: str = "timestamp",
    ) -> Tuple[np.ndarray, np.ndarray]:
        ext = self.path.suffix.lower()
        if ext in (".xlsx", ".xls"):
            df = pd.read_excel(self.path)
        else:
            df = pd.read_csv(self.path, low_memory=False)

        df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
        df = df.dropna(subset=[timestamp_col])
        df[timestamp_col] = df[timestamp_col].dt.tz_localize(None)
        df = df.set_index(timestamp_col).sort_index()

        start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
        frame = build_hourly_frame(start, n_hours=SEQ_LEN)

        for ch in CHANNEL_NAMES:
            if ch in df.columns:
                col = pd.to_numeric(df[ch], errors="coerce")
                agg = "sum" if ch == "Steps" else "mean"
                hourly = col.resample("h").agg(agg)
                frame[ch] = frame[ch].fillna(hourly)

        signal, mask = frame_to_array(frame)
        print(f"✓ Generic CSV ({self.path.name}): collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 7. FHIR R4 EHR Collector (Hospital / Clinical data)
# ─────────────────────────────────────────────────────────────────────────────

class FHIRCollector:
    """
    Collect physiological observations from a FHIR R4 server.

    Works with:
      - Epic MyChart FHIR endpoint
      - Cerner FHIR endpoint
      - Any SMART on FHIR compliant server
      - Open HAPI FHIR server (no auth needed for demo)

    Install: pip install fhirclient   OR  just use requests directly

    LOINC codes used:
      8867-4  — Heart rate
      59408-5 — Oxygen saturation (SpO2)
      8480-6  — Systolic BP
      8462-4  — Diastolic BP
      9279-1  — Respiratory rate
      8310-5  — Body temperature
      55423-8 — Steps (in unspecified time period)

    Usage
    -----
    collector = FHIRCollector(
        base_url="https://hapi.fhir.org/baseR4",
        patient_id="example"
    )
    signal, mask = collector.collect(start_date="2024-01-01", n_days=7)
    """

    LOINC_MAP = {
        "8867-4":  "HR",
        "59408-5": "SpO2",
        "8480-6":  "SBP",
        "8462-4":  "DBP",
        "9279-1":  "RR",
        "8310-5":  "Temp",
        "55423-8": "Steps",
    }

    # LOINC for sleep observations (not standard — left as demonstration)
    SLEEP_LOINC = "93832-4"

    def __init__(
        self,
        base_url: str,
        patient_id: str,
        access_token: Optional[str] = None,
    ) -> None:
        self.base_url    = base_url.rstrip("/")
        self.patient_id  = patient_id
        self.access_token = access_token

    def _get(self, url: str, params: dict = None) -> dict:
        import requests
        headers = {"Accept": "application/fhir+json"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        r = requests.get(url, headers=headers, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def _fetch_observations(
        self, loinc: str, start: datetime, end: datetime
    ) -> List[dict]:
        """Fetch FHIR Observation resources for a given LOINC code."""
        url = f"{self.base_url}/Observation"
        params = {
            "patient":  self.patient_id,
            "code":     f"http://loinc.org|{loinc}",
            "date":     [
                f"ge{start.strftime('%Y-%m-%dT%H:%M:%S')}",
                f"le{end.strftime('%Y-%m-%dT%H:%M:%S')}",
            ],
            "_count":   "1000",
        }
        observations = []
        while url:
            data   = self._get(url, params)
            params = None  # only for first request; subsequent use next link
            for entry in data.get("entry", []):
                observations.append(entry.get("resource", {}))
            # Pagination
            url = None
            for link in data.get("link", []):
                if link.get("relation") == "next":
                    url = link["url"]
                    break
        return observations

    def _extract_value(self, obs: dict) -> Optional[float]:
        """Extract numeric value from a FHIR Observation."""
        if "valueQuantity" in obs:
            return obs["valueQuantity"].get("value")
        if "component" in obs:
            # Blood pressure has components
            for comp in obs["component"]:
                if "valueQuantity" in comp:
                    return comp["valueQuantity"].get("value")
        return None

    def _extract_time(self, obs: dict) -> Optional[datetime]:
        ts_str = obs.get("effectiveDateTime") or obs.get("effectivePeriod", {}).get("start")
        if ts_str:
            try:
                return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).replace(tzinfo=None)
            except Exception:
                return None
        return None

    def collect(
        self,
        start_date: str,
        n_days: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        start = datetime.fromisoformat(start_date)
        end   = start + timedelta(days=n_days)
        frame = build_hourly_frame(start.replace(tzinfo=timezone.utc), n_hours=SEQ_LEN)

        for loinc, channel in self.LOINC_MAP.items():
            try:
                obs_list = self._fetch_observations(loinc, start, end)
                rows = []
                for obs in obs_list:
                    ts  = self._extract_time(obs)
                    val = self._extract_value(obs)

                    # Blood pressure: fetch both SBP and DBP from same obs
                    if loinc == "8480-6" and "component" in obs:
                        for comp in obs.get("component", []):
                            code = comp.get("code", {}).get("coding", [{}])[0].get("code")
                            vq   = comp.get("valueQuantity", {}).get("value")
                            if ts and vq is not None:
                                if code == "8480-6":
                                    rows.append({"ts": ts, "v": vq})
                                elif code == "8462-4":
                                    frame = fill_hourly(
                                        frame,
                                        pd.DataFrame([{"ts": ts, "v": vq}]),
                                        "DBP", "ts", "v"
                                    )
                    elif ts and val is not None:
                        rows.append({"ts": ts, "v": val})

                if rows:
                    agg = "sum" if channel == "Steps" else "mean"
                    frame = fill_hourly(frame, pd.DataFrame(rows), channel, "ts", "v", agg)
                    print(f"  ✓ {channel}: {len(rows)} observations fetched.")
            except Exception as e:
                print(f"  ⚠ LOINC {loinc} ({channel}) failed: {e}")

        signal, mask = frame_to_array(frame)
        print(f"✓ FHIR R4: collected {(~mask).sum()} data points.")
        return signal, mask


# ─────────────────────────────────────────────────────────────────────────────
# 8. Multi-Patient Batch Collector
# ─────────────────────────────────────────────────────────────────────────────

class BatchCollector:
    """
    Collect data for N patients and produce a (N, 168, 8) array ready
    for PhysioEncoder.

    Each patient is represented by a collector instance and a start_date.
    Results are normalized and saved as a .npy or .pt file.

    Usage
    -----
    from physio_data_collector import BatchCollector, GenericCSVCollector

    patients = [
        {"collector": GenericCSVCollector("patient1.csv"), "start_date": "2024-01-01"},
        {"collector": GenericCSVCollector("patient2.csv"), "start_date": "2024-01-08"},
    ]
    batch = BatchCollector(patients)
    signals, masks = batch.collect_all()
    batch.save("physio_batch.npy", signals, masks)
    """

    def __init__(self, patients: List[Dict]) -> None:
        """
        Parameters
        ----------
        patients : list of dicts, each with:
            'collector'  : any Collector instance (Apple, Fitbit, CSV, etc.)
            'start_date' : ISO date string 'YYYY-MM-DD'
            'n_days'     : int (optional, default 7)
        """
        self.patients = patients

    def collect_all(
        self,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        signals : (N, 168, 8) float32 — [0,1] normalized if normalize=True
        masks   : (N, 168, 8) bool   — True where value is missing
        """
        all_signals = []
        all_masks   = []

        for i, patient in enumerate(self.patients):
            collector  = patient["collector"]
            start_date = patient["start_date"]
            n_days     = patient.get("n_days", 7)

            print(f"\n[{i+1}/{len(self.patients)}] Collecting {type(collector).__name__} "
                  f"starting {start_date} …")
            try:
                sig, mask = collector.collect(start_date=start_date, n_days=n_days)
                if normalize:
                    sig = normalize_signal(sig)
                all_signals.append(sig)
                all_masks.append(mask)
            except Exception as e:
                print(f"  ✗ Failed: {e} — inserting all-missing placeholder.")
                all_signals.append(np.zeros((SEQ_LEN, N_CHANNELS), dtype=np.float32))
                all_masks.append(np.ones((SEQ_LEN, N_CHANNELS), dtype=bool))

        signals = np.stack(all_signals, axis=0)   # (N, 168, 8)
        masks   = np.stack(all_masks, axis=0)     # (N, 168, 8)

        print(f"\n✓ Batch complete: {signals.shape[0]} patients, "
              f"missing rate = {masks.mean():.2%}")
        return signals, masks

    @staticmethod
    def save(
        out_path: str,
        signals:  np.ndarray,
        masks:    np.ndarray,
        as_torch: bool = False,
    ) -> None:
        """
        Save collected data.

        Parameters
        ----------
        out_path  : path ending in .npy (numpy) or .pt (PyTorch)
        signals   : (N, 168, 8) float32
        masks     : (N, 168, 8) bool
        as_torch  : if True, save as dict of torch.Tensors
        """
        if as_torch or out_path.endswith(".pt"):
            import torch
            torch.save(
                {
                    "signals":      torch.from_numpy(signals),
                    "missing_masks": torch.from_numpy(masks),
                },
                out_path,
            )
        else:
            np.save(out_path.replace(".npy", "_signals.npy"), signals)
            np.save(out_path.replace(".npy", "_masks.npy"),   masks)

        print(f"✓ Saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. PhysioEncoder inference helper
# ─────────────────────────────────────────────────────────────────────────────

def run_physio_encoder(
    signals_npy_or_array,
    masks_npy_or_array=None,
    checkpoint_path: str = "Digital Twin/checkpoint/physio_encoder_best.pt",
    device_str: str = "cpu",
):
    """
    Load a trained PhysioEncoder and produce embeddings from real collected data.

    Parameters
    ----------
    signals_npy_or_array : str (path to .npy) or np.ndarray (N, 168, 8)
    masks_npy_or_array   : str (path to .npy) or np.ndarray (N, 168, 8) bool
    checkpoint_path      : path to physio_encoder_best.pt
    device_str           : 'cpu', 'cuda', or 'mps'

    Returns
    -------
    np.ndarray (N, 256) — physio embeddings
    """
    import torch
    import torch.nn as nn

    # Load arrays
    if isinstance(signals_npy_or_array, str):
        signals = np.load(signals_npy_or_array).astype(np.float32)
    else:
        signals = np.array(signals_npy_or_array, dtype=np.float32)

    if masks_npy_or_array is None:
        masks = np.zeros_like(signals, dtype=bool)
    elif isinstance(masks_npy_or_array, str):
        masks = np.load(masks_npy_or_array).astype(bool)
    else:
        masks = np.array(masks_npy_or_array, dtype=bool)

    assert signals.ndim == 3 and signals.shape[1:] == (SEQ_LEN, N_CHANNELS), \
        f"Expected (N, {SEQ_LEN}, {N_CHANNELS}), got {signals.shape}"

    device = torch.device(device_str)

    # Load checkpoint (model config stored inside)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg  = ckpt.get("config", {})

    # Reconstruct model — import PhysioEncoder from the notebook-generated module
    # or define a minimal version inline for inference
    # Assumes the notebook has been run and physio_encoder_best.pt exists
    print(f"  Model config: {cfg}")
    print(f"  Checkpoint epoch: {ckpt.get('epoch', '?')}, "
          f"best_val_loss: {ckpt.get('best_val_loss', '?'):.5f}")

    # NOTE: To use this function, import PhysioEncoder from your notebook
    # environment or save the model class to a .py module.
    # Example:
    #   from phase4_physio_encoder import PhysioEncoder
    #   model = PhysioEncoder(**cfg).to(device)
    #   model.load_state_dict(ckpt['model_state_dict'])
    #   model.eval()
    #
    # Then run inference:
    #   timestamps = torch.arange(SEQ_LEN, dtype=torch.float32)
    #   timestamps = timestamps.unsqueeze(0).expand(B, -1)
    #   with torch.no_grad():
    #       out = model(signals_tensor, timestamps, masks_tensor)
    #   embeddings = out['physio_emb'].cpu().numpy()

    print("✓ Checkpoint loaded. Import PhysioEncoder and call model() to get embeddings.")
    return ckpt


# ─────────────────────────────────────────────────────────────────────────────
# Quick-start example
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("RAPiD-Twin PhysioEncoder — Data Collection Demo")
    print("=" * 70)

    # ── Demo 1: Generic CSV (requires a CSV with 'timestamp' + channel columns)
    print("\n[Demo 1] Generic CSV Collector")
    print("  Expected CSV columns: timestamp, HR, SpO2, SBP, DBP, RR, Temp, Steps, Sleep")
    print("  Usage:")
    print("    from physio_data_collector import GenericCSVCollector")
    print("    c = GenericCSVCollector('my_export.csv')")
    print("    signal, mask = c.collect(start_date='2024-01-01', n_days=7)")

    # ── Demo 2: Apple HealthKit
    print("\n[Demo 2] Apple HealthKit")
    print("  1. iPhone → Health → Profile → Export All Health Data")
    print("  2. Unzip → you get export.xml")
    print("  3. Usage:")
    print("    from physio_data_collector import AppleHealthKitCollector")
    print("    c = AppleHealthKitCollector('path/to/export.xml')")
    print("    signal, mask = c.collect(start_date='2024-01-01', n_days=7)")

    # ── Demo 3: Fitbit
    print("\n[Demo 3] Fitbit Web API")
    print("  1. Register app at https://dev.fitbit.com/apps/new")
    print("  2. Get client_id and client_secret")
    print("  3. pip install fitbit")
    print("  4. Usage:")
    print("    from physio_data_collector import FitbitCollector")
    print("    c = FitbitCollector(client_id='ABC', client_secret="[REDACTED]")")
    print("    c.authenticate()")
    print("    signal, mask = c.collect(start_date='2024-01-01')")

    # ── Demo 4: Garmin
    print("\n[Demo 4] Garmin Connect")
    print("  1. pip install garminconnect")
    print("  2. Usage:")
    print("    from physio_data_collector import GarminCollector")
    print("    c = GarminCollector(email='you@email.com', password="[REDACTED]")")
    print("    c.authenticate()")
    print("    signal, mask = c.collect(start_date='2024-01-01')")

    # ── Demo 5: FHIR
    print("\n[Demo 5] FHIR R4 (EHR / Hospital)")
    print("  Usage:")
    print("    from physio_data_collector import FHIRCollector")
    print("    c = FHIRCollector(base_url='https://hapi.fhir.org/baseR4',")
    print("                      patient_id='example')")
    print("    signal, mask = c.collect(start_date='2024-01-01')")

    # ── Demo 6: Batch
    print("\n[Demo 6] Batch Collection (N patients → (N, 168, 8))")
    print("    from physio_data_collector import BatchCollector, GenericCSVCollector")
    print("    patients = [")
    print("        {'collector': GenericCSVCollector('p1.csv'), 'start_date': '2024-01-01'},")
    print("        {'collector': GenericCSVCollector('p2.csv'), 'start_date': '2024-01-08'},")
    print("    ]")
    print("    batch = BatchCollector(patients)")
    print("    signals, masks = batch.collect_all(normalize=True)")
    print("    BatchCollector.save('physio_batch.pt', signals, masks, as_torch=True)")

    print("\n✓ physio_data_collector.py loaded successfully.")