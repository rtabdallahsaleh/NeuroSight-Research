# NeuroSight v1.0



## Overview



NeuroSight is a research-oriented deep learning framework for automated brain tumor classification using magnetic resonance imaging (MRI).



The framework consists of two stages:



- Stage 1: EfficientNetB1 for binary tumor detection.

- Stage 2: EfficientNetB2 for tumor subtype classification.



The four reference classes are glioma, meningioma, no tumor, and pituitary tumor.



## Authors



- Abdullah Saleh

- Siti Hajar Zuber

- Marwan Alshipli

- Noorazrul Yahya



## Research dataset summary



| Dataset characteristic | Images |

|---|---:|

| Initially screened development images | 7,200 |

| Retained development images | 6,869 |

| Training images | 5,495 |

| Development validation images | 1,374 |

| External evaluation images | 865 |



## Research results



| Metric | Development validation | External evaluation |

|---|---:|---:|

| Accuracy | 86.32% | 31.91% |

| Macro-F1 | 0.8610 | 0.3539 |

| Expected calibration error | 0.0303 | 0.3608 |



The development validation dataset was used for model selection, calibration, and threshold optimization. It was not an independent test dataset.



The deterioration in external performance demonstrates substantial limitations in model generalizability.



## Repository contents



This code-only repository contains:



- Dataset auditing and partitioning scripts.

- Model training and inference scripts.

- External evaluation scripts.

- Artifact integrity verification scripts.

- Streamlit research application source code.

- Selected figure-generation scripts.

- Software dependency specifications.



## Installation



The original computational environment used Python 3.13.7 on Windows 11.



Create a virtual environment:



```bash

python -m venv .venv

```



Activate the environment on Windows:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



Install the direct dependencies:



```bash

python -m pip install -r requirements.txt

```



The recorded original and verified fresh-environment dependencies are provided in `requirements-full.txt` and `requirements-verified.txt`, respectively.



## Artifact availability



This repository does not contain:



- Original MRI images.

- Trained model weights.

- Patient-level dataset manifests.

- Individual prediction records.

- Complete frozen evaluation artifacts.



Consequently, the source code alone is insufficient to execute the complete inference application or reproduce the reported evaluation results.



Access to additional research artifacts is subject to applicable institutional, ethical, privacy, and third-party dataset requirements.



## Computational verification



The complete research package underwent:



- SHA-256 verification of 14 frozen model artifacts.

- SHA-256 verification of 865 external MRI images.

- Complete external evaluation replay.

- Numerical comparison of original and reproduced prediction arrays.

- Fresh-environment dependency installation.

- Application inference verification using 32 previously evaluated MRI images, with 100% prediction agreement.



These checks demonstrate computational repeatability within the tested environment, not independent clinical validation.



## Limitations



- Retrospective evaluation.

- Patient-level independence could not be established.

- Heterogeneous external MRI acquisition and preprocessing conditions.

- Confounding between external dataset source and diagnostic class.

- Limited external generalizability and calibration.

- No prospective clinical validation.

- Cross-platform reproducibility has not been established.



## License and third-party data



Third-party datasets remain subject to their respective licenses and access conditions.



The NeuroSight source code and associated documentation are released under the MIT License. See the LICENSE file for details. This license does not extend to third-party datasets, MRI images, trained model weights, restricted manifests, or individual prediction records.



## Citation



Manuscript citation and persistent repository DOI will be provided when available.



## Correspondence



Abdullah Saleh

Universiti Kebangsaan Malaysia (UKM)

Email: p152085@siswa.ukm.edu.my



## Disclaimer



NeuroSight is intended exclusively for academic and research purposes. It is not a clinically validated medical device and must not be used for clinical diagnosis or treatment decisions.





## Restricted Research Components



The original meningioma dataset download script is excluded from this public code distribution because it contains dataset-specific patient and examination identifiers and source file paths.



The original script is preserved within the restricted research archive to maintain computational traceability.



Access to this script and associated research artifacts is subject to applicable dataset permissions and institutional requirements.
