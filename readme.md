# RAKSHAK — AI Video Content Moderation System (Prototype)

> **Confidentiality & NDA Notice**  
> This project was developed under a signed **Non-Disclosure Agreement (NDA)** at Palanam Tech. Consequently, proprietary production code, datasets, platform integrations, and **actual trained model weights are not included** in this repository.  
>  
> This repository contains **prototype program files only**, shared to demonstrate code structure, modeling approach, and engineering practices.

---

## Overview

**RAKSHAK** is an AI-powered multi-class video content moderation system built around a custom **Attention-Augmented CNN + Temporal LSTM** architecture.

While the production implementation and trained artifacts remain confidential, this repository serves as a high-level reference for the prototyping phase of the model pipeline.

## What Is Included vs. Excluded

**Included in this repository:**
* Prototype model definition and architecture scripts
* Sample preprocessing and training pipeline structure
* Configuration templates and boilerplate utilities

**Excluded due to NDA:**
* Trained model weights / checkpoints (`.pt`, `.pth`, `.h5`, etc.)
* Proprietary training and validation datasets
* Production adapter modules and external platform SDK integrations
* Production FastAPI deployment configurations and internal business logic

## Tech Stack (High-Level)

* **Language:** Python
* **Deep Learning & Computer Vision:** PyTorch, OpenCV
* **Backend & APIs (Production Architecture):** FastAPI, Pydantic, Async BackgroundTasks
* **Data & Evaluation:** NumPy, Pandas, Scikit-Learn

## Research Paper (In Progress)

A research paper detailing the model architecture, training methodology, and comparative performance benchmarks is currently being co-authored. Updates or a preprint link will be added here once cleared for publication.

## Further Discussion

Although I cannot share proprietary source code or trained weights, I am happy to walk through the technology stack, architectural decisions, engineering trade-offs, and key learnings from building this system.

* **Author:** Divyesh Kulshreshtha
* **Email:** divyeshk09.prf@gmail.com
* **Phone:** +91 8707457622