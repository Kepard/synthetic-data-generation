# Machine Learning Project – M1 ISD

## Project Overview

Welcome to the **M1 ISD Machine Learning Project repository**!  
This repository contains all the materials for the course project, including:

- Slides introducing the project  
- Two project topics for students to choose from  

Students will work in **groups of 4**. Each group selects **one topic** and completes the associated tasks.

---

## Student Group Information

**Group members (add your names here):**

| Student 1 | Student 2 | Student 3 | Student 4 |
|-----------|-----------|-----------|-----------|
|           |           |           |           |

---

## Project Topics

### **Topic 1 – High Utility Itemset Mining (HUIM) via Declarative Modeling**

**Objective:**  
Study and model the HUIM problem using a declarative approach with ChocoMining.  

**Tasks:**
- **Part 1 – Modeling (ChocoMining)**  
  - Implement a HUIM model using ChocoMining  
  - Define items, utilities, and the minimum utility threshold  
  - Ensure the model correctly enumerates high-utility itemsets  
  - [ChocoMining link](https://gitlab.com/chaver/choco-mining)

- **Part 2 – Experimental Evaluation**  
  - Compare your declarative HUIM model with state-of-the-art specialized algorithms from SPMF  
  - Use benchmark datasets: [SPMF datasets](https://www.philippe-fournier-viger.com/spmf/index.php?link=datasets.php)  
  - Evaluate performance: runtime, number of patterns, scalability  
  - [SPMF link](https://www.philippe-fournier-viger.com/spmf/)

- **Part 3 – User Constraints**  
  - Design and add user-defined constraints (item inclusion/exclusion, size limits, utility bounds)  
  - Study their impact on performance and solution space  
  - Compare declarative vs. specialized approaches under constraints  

- **Bonus 1 – SAT-based Approach**  
  - Model HUIM (or a constrained variant) using SAT or MaxSAT  
  - Compare SAT-based solving with ChocoMining and SPMF  
  - Discuss strengths and limitations of SAT vs. CP vs. specialized algorithms  
  - [Paper link](https://hal.science/hal-03466365v1)

- **Bonus 2 – Global Constraints (ChocoMining)**  
  - Propose and implement a global HUIM constraint  
  - Discuss expressiveness vs. efficiency  

---

### **Topic 2 – LLM-Based Synthetic Data for Pattern Mining**

**Objective:**  
Study and implement synthetic transactional data generation using Large Language Models (LLMs) for pattern mining experiments.  

**Tasks:**
- **Part 1 – Literature Review and Prompt Design**  
  - Review existing methods for synthetic data generation (classical and AI-based)  
  - Identify key dataset properties: density, sparsity, item distribution, frequent/rare patterns, temporal evolution  
  - Design prompts to guide the LLM for structured dataset generation
  - Reference implementation / inspiration: [IBMGenerator on GitHub](https://github.com/zakimjz/IBMGenerator)


- **Part 2 – Data Generation and Experimental Evaluation**  
  - Generate synthetic datasets using LLMs with different parameters  
  - Validate dataset properties using statistics and visualization  
  - Evaluate using SPMF algorithms: number of patterns, runtime, scalability  

- **Part 3 – Dataset Repository and Documentation**  
  - Organize datasets in a clear repository structure  
  - Include README, metadata, and regeneration scripts for reproducibility  


---

## Notes

- Each group should work collaboratively and document their steps carefully.  
- The repository should allow instructors or other students to **reproduce the results easily**.  
- Remember to include: code, slides, datasets (if applicable), and reports.  
