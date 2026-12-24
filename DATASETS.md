# NeuroSight v1.0 — Dataset Sources



## 1. Development dataset



Brain Tumor MRI Dataset, distributed through Kaggle.



Candidate source:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset



- Initially screened images: 7,200

- Retained images: 6,869

- Training images: 5,495

- Development validation images: 1,374

- Reference classes: glioma, meningioma, no tumor, and pituitary tumor.



The exact downloaded dataset revision could not be established. Duplicate and similarity screening was performed before partitioning, but patient-level independence could not be confirmed.



## 2. External evaluation datasets



| Dataset | Reference class | Images |

|---|---|---:|

| UCSF-PDGM | Glioma | 495 |

| BraTS 2023 MEN | Meningioma | 136 |

| Mindboggle-101 | No-tumor proxy controls | 98 |

| UCL Pituitary Tumor | Pituitary tumor | 136 |

| Total | | 865 |



The external evaluation used selected representative MRI slices rather than complete MRI examinations.



## 3. Dataset access



### UCSF-PDGM



Original collection:

https://www.cancerimagingarchive.net/collection/ucsf-pdgm/



### BraTS 2023 MEN



Distribution repository:

https://huggingface.co/datasets/MedOtter/brats2023-men-dataset



Recorded distribution revision:



`91a73ae5e315d58ea6ea78a52d43f8db7a346494`



### Mindboggle-101



Distribution repository:

https://huggingface.co/datasets/MedOtter/Mindboggle-101



### UCL Pituitary Tumor



Distribution repository:

https://huggingface.co/datasets/MedOtter/Pituitary_tumor



## 4. Licensing and redistribution



Researchers must obtain datasets directly from their respective providers and comply with applicable licenses, access agreements, attribution requirements, and redistribution restrictions.



The public NeuroSight repository does not redistribute original MRI images, source dataset archives, patient-level manifests, or individual prediction records.



Third-party dataset permissions remain subject to verification. Inclusion of a dataset link does not imply authorization to redistribute its contents or derived artifacts.



## 5. Reproducibility limitations



- The exact development dataset revision remains unresolved.

- Exact download revisions for several external datasets could not be established.

- Patient-level independence could not be confirmed for the development dataset.

- Each external reference class originated from a different source collection.

- Mindboggle-101 images were used as proxy controls rather than independently confirmed tumor-negative clinical examinations.

- Complete evaluation reproduction requires additional research artifacts not included in this code-only repository.



## 6. Research use



NeuroSight is intended exclusively for academic and research purposes and is not intended for clinical diagnosis.



