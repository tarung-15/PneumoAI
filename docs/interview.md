# Explaining PneumoAI in an interview

**Resume description.** Built a pediatric radiograph research prototype with TensorFlow VGG16, a custom CNN, a HOG Random Forest, a Django API and a React dashboard. Evaluated the frozen model on 256 exams from 113 held-out patients, reporting 96.1% sensitivity, 26.3% specificity and ROC-AUC 0.782. Implemented Grad-CAM, calibration, patient-bootstrap intervals and sample-only inference.

**Why change datasets?** The first pediatric archive had ambiguous patient linkage and repeated image content. RSNA-to-NIH linkage allowed grouping 1,276 pediatric exams by 561 original patients. The new target is radiologist-annotated lung opacity associated with possible pneumonia. Clinical infection status is unavailable.

**How did you choose the model?** Validation average precision drove selection with a predefined tie rule. The frozen VGG16 was calibrated on a separate 128-exam partition. The test set estimated the locked pipeline once.

**What did the false alarms teach you?** On the test set VGG16 recovered 74 of 77 annotated opacities and flagged 132 of 179 reference-negative exams. A sensitivity-focused operating point and limited ranking performance both matter. Trying additional thresholds on the same test set would compromise the independent estimate.

**How do you know training and inference agree?** The backend shares resizing and input adaptation code with research. The frozen checkpoint owns VGG preprocessing. A local HTTP test compares the served calibrated score to the saved validation prediction, and browser verification checks the displayed value.

**What does Grad-CAM measure?** Spatially averaged logit gradients weight the 512 channels of the last convolution. The sign follows the predicted class. Upsampling a 14 by 14 map has limited localization precision. The map can highlight a shortcut or accompany a wrong decision.

**How did you challenge generalization?** Equal-area central and border masks changed 30 and 10 of 125 validation decisions respectively. All 30 reference-negative AP exams were flagged. Patient mix and acquisition effects are confounded. Independent multisite validation and clinical review would be necessary before discussing broader use.

**Why allow only known sample IDs?** Blank and noise images crossed the model threshold. A curated server-side registry restricts inputs, verifies bytes and avoids collecting medical uploads. We still need manual review for visible identifiers and distribution rights before publishing a sample.

**What would you improve first?** Study false positives across hospitals and acquisition settings, increase representation of younger children, and evaluate changes against a fresh patient-level holdout. Report the new dataset, operating point and uncertainty alongside earlier results.
