# Quantization study results summary

| Criterion | Scope | DR grade | Method | Lowest level | Mean at level | Threshold | Status |
|---|---|---:|---|---:|---:|---|---|
| ssim_threshold | all | all | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| ssim_threshold | all | all | uniform_green | 16 | 0.9528653374314309 | >= 0.950 | evaluated |
| ssim_threshold | all | all | uniform_rgb | 64 | 0.9833268132805825 | >= 0.950 | evaluated |
| ssim_threshold | grade | 0 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| ssim_threshold | grade | 0 | uniform_green | 32 | 0.9811613857746124 | >= 0.950 | evaluated |
| ssim_threshold | grade | 0 | uniform_rgb | 64 | 0.9833095729351043 | >= 0.950 | evaluated |
| ssim_threshold | grade | 1 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| ssim_threshold | grade | 1 | uniform_green | 16 | 0.9528306901454926 | >= 0.950 | evaluated |
| ssim_threshold | grade | 1 | uniform_rgb | 64 | 0.9838051497936249 | >= 0.950 | evaluated |
| ssim_threshold | grade | 2 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| ssim_threshold | grade | 2 | uniform_green | 16 | 0.9511220812797546 | >= 0.950 | evaluated |
| ssim_threshold | grade | 2 | uniform_rgb | 64 | 0.9830365553498268 | >= 0.950 | evaluated |
| ssim_threshold | grade | 3 | kmeans_rgb | 64 | 0.9505372926592827 | >= 0.950 | evaluated |
| ssim_threshold | grade | 3 | uniform_green | 16 | 0.9539991214871406 | >= 0.950 | evaluated |
| ssim_threshold | grade | 3 | uniform_rgb | 64 | 0.9830319613218308 | >= 0.950 | evaluated |
| ssim_threshold | grade | 4 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| ssim_threshold | grade | 4 | uniform_green | 16 | 0.9566415250301361 | >= 0.950 | evaluated |
| ssim_threshold | grade | 4 | uniform_rgb | 64 | 0.9834508270025253 | >= 0.950 | evaluated |
| agreement_dice_within_2pct | all | all | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | all | all | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | all | all | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 0 | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | grade | 0 | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 0 | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 1 | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | grade | 1 | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 1 | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 2 | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | grade | 2 | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 2 | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 3 | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | grade | 3 | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 3 | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 4 | kmeans_rgb | NA | NA | within 2.0% of paired 256-level baseline | no_level_passed |
| agreement_dice_within_2pct | grade | 4 | uniform_green | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| agreement_dice_within_2pct | grade | 4 | uniform_rgb | 256 | 1.0 | within 2.0% of paired 256-level baseline | evaluated |
| embedding_cosine_threshold | all | all | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | all | all | uniform_green | 32 | 0.9842389977949406 | >= 0.950 | evaluated |
| embedding_cosine_threshold | all | all | uniform_rgb | 32 | 0.9759183498831371 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 0 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | grade | 0 | uniform_green | 32 | 0.9869601696932946 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 0 | uniform_rgb | 32 | 0.9786394517064542 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 1 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | grade | 1 | uniform_green | 16 | 0.9541635355694152 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 1 | uniform_rgb | 32 | 0.9835912092413752 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 2 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | grade | 2 | uniform_green | 32 | 0.9792736461321336 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 2 | uniform_rgb | 32 | 0.9694152212891719 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 3 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | grade | 3 | uniform_green | 32 | 0.9827506829972623 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 3 | uniform_rgb | 32 | 0.9744355376255527 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 4 | kmeans_rgb | NA | NA | >= 0.950 | no_level_passed |
| embedding_cosine_threshold | grade | 4 | uniform_green | 32 | 0.9823613330604541 | >= 0.950 | evaluated |
| embedding_cosine_threshold | grade | 4 | uniform_rgb | 32 | 0.9735103295531315 | >= 0.950 | evaluated |
| classifier_kappa_within_tolerance | all | all | kmeans_rgb | NA | NA | within 5.0% of paired 256-level baseline | no_level_passed |
| classifier_kappa_within_tolerance | all | all | uniform_green | 128 | 0.3489932885906041 | within 5.0% of paired 256-level baseline | evaluated |
| classifier_kappa_within_tolerance | all | all | uniform_rgb | 8 | 0.3384615384615385 | within 5.0% of paired 256-level baseline | evaluated |
| classifier_kappa_within_tolerance | grade | 0 | kmeans_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 0 | uniform_green | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 0 | uniform_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 1 | kmeans_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 1 | uniform_green | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 1 | uniform_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 2 | kmeans_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 2 | uniform_green | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 2 | uniform_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 3 | kmeans_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 3 | uniform_green | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 3 | uniform_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 4 | kmeans_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 4 | uniform_green | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
| classifier_kappa_within_tolerance | grade | 4 | uniform_rgb | NA | NA | cohort-level criterion; not defined within a single grade | not_applicable_grade_scope |
