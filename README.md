# Morphology-guided oral histopathology classification

Research software contributor: **Syed Khasim**. Repository owner: [drsyedkhasim031-hub](https://github.com/drsyedkhasim031-hub). This is a newly written reference implementation for experiments on prepared H&E patches. It is not the recovered code or trained weights from the original runs. Keep private study records and experiment outputs outside Git.

## Install and verify

Use Python 3.12 in a fresh virtual environment. The default dependencies cover CPU reference tests and TorchVision comparators. For accelerated training install an officially matched CUDA torch/torchvision pair, then the remaining requirements. Record the resolved wheels, driver, hardware and environment for each real run. PathoSAM and CONCH are optional integrations with separate weight access requirements.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v

For a local synthetic smoke run:

    python -m tests.synthetic private/demo
    python -m oral.run cv --manifest private/demo/manifest.csv --out runs/demo --fold 1 --offline-random --epochs 1 --steps 1 --accumulate 1 --batch 1 --device cpu
    python -m oral.infer runs/demo/fold1/student.pt private/demo/img000.png

Smoke runs verify software behaviour. Their predictions have no scientific significance. For real runs omit the random-initialisation flag and give the model access to appropriate pretrained weights.

## Source inventory and harmonisation

Keep native archives immutable under a private data root. Retain version, archive checksum, original release partition, image and patch linkage, magnification with its type (objective versus effective), specimen or lesion ID where supplied, and the applicable use terms. Never derive patient IDs by balancing classes or dividing a count into patients.

The canonical manifest is CSV, one row per prepared patch. Columns are cohort, patient, image, patch, path, label, lesion, mag, region and mask. All identifiers are strings, scoped by cohort. Use stable de-identified IDs. Paths resolve relative to the manifest. The mask is the path to a private scored instance archive; only eligible fitting branches open it. Empty fields are allowed for optional columns.

* ORCHID uses Normal, OSMF, WD, MD and PD. Treat the supplied patches as supplied. Use the verified patient and parent-image mapping across the source partitions.
* Rahman uses Normal and OSCC. Each field has a parent patient and an image ID. Per-patient scoring requires the actual linkage. Field diagnosis is secondary.
* NDB-UFES uses Leukoplakia and OSCC. Preserve lesion and patient IDs; leukoplakia with or without dysplasia is one binary reference-negative category. Reconcile the source diagnoses against the evaluation manifest before interpreting a result.
* Multi-OSCC uses WD, MD and PD. Source codes 0/1/2 map in that order. Each patient must have a core and edge image at each of 200, 400 and 1000 times magnification. Each prepared patch carries the same patient grade. This cohort is grading-only.

For source records, supply all identity columns, label, native path, and a policy per row. Give each native field a stable image ID and each supplied patch a unique patch ID within its image. Set mag to the integer string and region to core or edge for Multi-OSCC. Use policy supplied for verified 512 × 512 inputs, tile for native images with an explicit integer stride, or resize for a deliberate whole-field bilinear resize. The choices for external records are user-specified reconstruction settings. Make the choice before scoring. The preparation program records native width, height and crop origin. Micrometres per pixel and physical comparability require independent metadata.

    python -m oral.prepare images --manifest private/source.csv --out private/prepared
    python -m oral.run validate --manifest private/prepared/manifest.csv --out runs/validation
    python -m oral.run split --manifest private/prepared/manifest.csv --seed 42 --out private/splits

Split generation is a seeded reconstruction, stratified by source class at patient level. With the full balanced ORCHID release it yields the documented five outer partitions and three inner partitions. It cannot identify the historical fold assignments. The source model has a separate stratified fitting/calibration partition. The split command exports both schemes. Treat images with suspected duplicate content across patients as a data-curation issue before the run.

## Frozen morphology teacher

Install the upstream PathoSAM/micro-sam and Segment Anything dependencies in a separate environment following the linked projects. Supply an authorised local PathoSAM SAM-compatible checkpoint, its actual SHA-256 digest, the matching backbone type and the verified fitting manifest. The adapter uses the upstream automatic mask generator with predicted IoU as the instance-confidence proxy. It is an explicit new teacher configuration. Upstream decoder-based modes do not necessarily expose the same score. Do not fabricate confidences from a binary or ID-only export.

    python -m oral.teacher --manifest private/splits/fold1/fit.csv --output private/teacher-fold1 --checkpoint /private/weights/teacher.pt --sha256 "$TEACHER_SHA256" --backbone vit_b --device cuda
    python -m oral.prepare attach-masks --manifest private/prepared/manifest.csv --cache-manifest private/teacher-fold1/fitting.csv --out private/input-fold1

Use the backbone type appropriate for the supplied weights. The fitting cache is detached and keyed back to source identities and paths. Scoring uses H&E images alone. The same deterministic cached pseudo-target may be reused when a patch enters an inner fitting split; reference stain selection and descriptor statistics are recomputed separately inside each fitting partition. Reference or external clinical data and external scores do not inform inner selection.

## Train, calibrate and test

Steps are microbatches per epoch and must be supplied explicitly. A full protocol run uses 16 source patches per microbatch, two views per patch, and two microbatches per update. Set STEPS to a positive even number for the default accumulation. Fix it prospectively across comparable runs. SEED is a reconstruction seed. Set a distinct output directory for each run. A partially written directory is preserved; rerun into a fresh path after diagnosing the failure.

    python -m oral.run cv --manifest private/input-fold1/manifest.csv --model proposed --fold 1 --steps "$STEPS" --seed 42 --out runs/proposed-1
    python -m oral.run cv --manifest private/input-fold1/manifest.csv --model proposed --fold 1 --steps "$STEPS" --search --durations 40 --out runs/search-1

The first command evaluates the documented H3 configuration and duration as a prespecified configuration. The second performs a new inner search over six configurations and refits on outer-fitting patients. To compare durations, provide a prespecified list after --durations. Selection uses mean inner patient diagnostic NLL, then grading QWK on exact ties for models that produce grades. The original per-fold selections, search chronology and historical steps per epoch were not recovered. A search may select a configuration other than H3.

Repeat the teacher attachment and fold-specific training commands for folds 2–5 with their own fitting manifests. With a private manifest containing verified cache paths for every required fitting record, cv without --fold runs all five directly. To pool five separate runs:

    python -m oral.collect --manifest private/prepared/manifest.csv --out runs/proposed-pooled runs/proposed-1/fold1 runs/proposed-2/fold2 runs/proposed-3/fold3 runs/proposed-4/fold4 runs/proposed-5/fold5

Run each diagnostic comparator on the same splits. These diagnostic-only heads are not assigned grading metrics. The new comparator protocol uses ImageNet initialisation and full fine-tuning for the convolutional and Swin backbones; CONCH uses its frozen encoder and its official preprocessing plus a trainable linear head. In the ConvNeXt-T + FPN comparator, the four pyramid outputs are globally averaged, concatenated and passed to a diagnostic layer. This is a diagnostic feature-fusion comparator with no teacher auxiliary loss. These comparator details describe the new experiments.

    for model in resnet50 densenet121 efficientnet_v2_s swin_t convnext_tiny convnext_fpn; do
        python -m oral.run cv --manifest private/prepared/manifest.csv --model "$model" --steps "$STEPS" --seed 42 --out "runs/$model"
    done
    python -m oral.run cv --manifest private/prepared/manifest.csv --model conch --conch /private/weights/conch.bin --steps "$STEPS" --seed 42 --out runs/conch

Install CONCH from the official repository into a compatible environment and acquire the original conch_ViT-B-16 model through its authorised process. The code uses the upstream local-checkpoint loader and the unprojected image embedding. CONCH's official tensor resolution and normalisation may differ from the TorchVision path; record this in the comparator protocol. Calibrate comparators with the same patient-level procedure. Report the prespecified versus independently tuned protocol and the number of trials per model.

For external assessment, generate a teacher cache using private/splits/source/fit.csv, attach it to the combined manifest, and run:

    python -m oral.run external --manifest private/input-source/manifest.csv --model proposed --steps "$STEPS" --seed 42 --out runs/external

The source model fits and calibrates only on ORCHID. The internal and source-only models are distinct checkpoints. Average diagnostic and grade probabilities within images, then weight images equally within each patient or NDB-UFES lesion. Apply diagnostic temperature scaling after unit aggregation. External diagnosis uses calibrated OSCC probability at threshold 0.50; Multi-OSCC uses grade argmax after six-image averaging. Report each cohort, endpoint and evaluation unit separately. The per-field Rahman output is an additional file. All predictions, patient mappings, fitted parameters and metrics are private run products.

## Sensitivity, paired comparisons and uncertainty

Use --ab with full, no_teacher, no_fpn_loss, no_anchors, no_nuclear, no_spatial, no_relation, untyped, uniform, softmax_grade or no_stain. Hold the comparison protocol fixed and vary one setting per run. To compare query counts, pass --queries 2, 4, 8 or 16 in prespecified runs. Score entries per patch for the two-family relation stack are depth × heads × (2 × queries + 1)². Record device memory and latency separately if measured.

    python -m oral.run score --checkpoint runs/proposed-1/fold1/student.pt --manifest runs/proposed-1/fold1/manifest_ORCHID.csv --condition jpeg70 --out runs/jpeg-fold1
    python -m oral.compare runs/proposed-pooled/oof.csv resnet50=runs/resnet50/oof.csv densenet121=runs/densenet121/oof.csv efficientnet_v2_s=runs/efficientnet_v2_s/oof.csv swin_t=runs/swin_t/oof.csv convnext_tiny=runs/convnext_tiny/oof.csv convnext_fpn=runs/convnext_fpn/oof.csv conch=runs/conch/oof.csv
    python -m oral.uncertainty runs/proposed-pooled/oof.csv --endpoint diagnosis_and_grade --metric accuracy --seed 42
    python -m oral.uncertainty runs/external/source/units_Multi-OSCC.csv --endpoint conditional_grade --metric pd_recall --seed 42

The score command also accepts original, stain15, stain30, blur06 and blur12. It checks the registered outer-test roster before internal rescoring. For deployment, oral.infer reads one unlabelled prepared H&E patch. Its probabilities are patch-level outputs before unit aggregation and calibration. For Rahman use separate unit files for field- and patient-level intervals. NDB-UFES confidence intervals resample patients with all their lesions. The bootstrap here is an unstratified patient percentile procedure conditional on fixed predictions, a declared reconstruction choice. The comparison command uses exact paired McNemar tests and Holm adjustment across the supplied family.

## Resource links

* ORCHID source [training release](https://zenodo.org/records/12636426) and [validation and test release](https://zenodo.org/records/12646943).
* [Rahman version 2](https://data.mendeley.com/datasets/ftmp4cvtmb/2), [NDB-UFES version 4](https://data.mendeley.com/datasets/bbmmm4wgr8/4), [Multi-OSCC release](https://zenodo.org/records/16842637) and [provider repository](https://github.com/guanjinquan/OSCC-PathologyImageDataset).
* [PathoSAM](https://github.com/computational-cell-analytics/patho-sam), [micro-sam](https://github.com/computational-cell-analytics/micro-sam) and [Segment Anything](https://github.com/facebookresearch/segment-anything).
* [TorchVision model zoo](https://docs.pytorch.org/vision/stable/models.html), [TorchVision FPN](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.FeaturePyramidNetwork.html), [CONCH source](https://github.com/mahmoodlab/CONCH) and [CONCH gated weights](https://huggingface.co/MahmoodLab/conch).
* [PyTorch installation](https://pytorch.org/get-started/locally/), [scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [GitHub CLI repository creation](https://cli.github.com/manual/gh_repo_create).

## Documented method and reconstruction choices

The model uses the four ConvNeXt-T stages, two descriptor-supervised query families, a patch-global token, a relation transformer, diagnostic and ordinal grade heads, and three training-only spatial maps. The default schedule, two-view objective, loss coefficients, eligibility rules and documented H3 dimensions are encoded in the source. Calibrators operate on aggregated probabilities. The auxiliary decoder and descriptor heads are bypassed by inference; the local checkpoint includes these modules for further research.

The following choices implement behaviour missing from the historical records. The router scores each query with a global patch summary and mixes two per-scale cross-attention updates. The ordinal head uses q2 = q1 × sigmoid(second logit). Foreground confidence uses pure target cells. Density kernels use finite-grid renormalisation. Map supervision divides predicted and target densities by the retained count, clamped to one. The distance head uses max reduction in a 4 × 4 cell. Neighbour summaries use kth-neighbour distance. Occupancy defaults to an 8 × 8 grid, descriptors use population moments and zero for undefined CVs, and constant dimensions use unit scale. Perimeter counts exposed pixel edges; solidity uses a convex hull of pixel corners. The stain medoid uses six CIELAB moments and Euclidean distance across fitting parent-image signatures. Reference stain perturbation and test stain conditions use fixed stain vectors with concentration scaling. These are image-coordinate descriptors, without a common physical calibration.

The untyped ablation uses a single doubled-size bank, shared scale access and no family-specific anchors. The uniform ablation uses equal scale weights. The CONCH transform, comparator FPN use, downstream activation, ordinal parameterisation, microbatch count, default seed, bootstrap details and missing historical external geometry are documented research choices. Check verified historical records before claiming equivalence. Real-data training, scientific performance, clinical validity and exact reproduction require separate evidence.

Contributor: Syed Khasim. Upstream authors retain credit for their datasets, architectures and software. Choose a repository software licence with the owner separately; upstream licences continue to apply to their respective components.
