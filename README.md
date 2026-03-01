### AAAI 2026 Submission #4787
### CollaSpace: Consistency-Aware Space Collaboration for Contrastive Semi-Supervised Medical Image Segmentation
This supplementary code package provides the core implementation of CollaSpace, including data preprocessing, model training, and key modules aligned with specific sections of the AAAI 2026 submission.


### Usage

1. Clone the repo

2. Download the data and put the data in  `../data/ACDC` or `../data/Synapse` 

3. Preprocessing the data

   ```
   cd Collaspace_code
   python acdc_data_processing.py 
   ```

4. Train the model

   ```
   cd Collaspace_code
   bash train_acdc_unet_semi_seg.sh
   ```

5. Test the model

   ```
   cd Collaspace_code
   bash test_acdc_unet_semi_seg.sh
   ```

### Main Content

1. Environment

```
environment.yml 
```

2. ACDC Data Preprocessing:

```
acdc_data_processing.py   # Related to the "Datasets and Metrics" section of the paper.
```

3. Main Codebase

```
main.py                   # Related to most of the content in the "Method" section of the paper.
dual_student_sup.py       # Related to the "Supervision from Representation Space" section of the paper.
cc_compute.py             # Related to the "CC Metric Calculation"  of the paper.
ema_threshold.py          # Related to the "Dynamic Thresholding" section of the paper.
loss_multi_proto_cl.py    # Related to the "Prototype-based Contrastive Loss" of the paper.
dataset_inverse.py        # Related to the "Data Loading" of the paper.
```

4. Experimental  Analysis

```
# Related to the "Effectiveness of Consistency Count" section of the paper.
exp_fig6.py              # pseudo-label quality and quantity
exp_fig7.py              # Pixel data maps and set transformations
```

Note: This appendix includes core implementation files only. The complete codebase will be released upon paper acceptance.
