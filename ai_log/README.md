# AI Agent Log

## AI Tool Used

OpenAI ChatGPT

## Purpose

ChatGPT was used throughout this project to assist with Python programming, data preprocessing, machine learning implementation, model evaluation, debugging, and repository organization. The AI agent helped translate the original project proposal into a structured and reproducible machine learning pipeline.

## Prompts and Outputs

| Prompt / Request Summary | AI Output | What Was Kept |
|---|---|---|
| Develop a machine learning project based on the approved proposal. | Created a structured machine learning pipeline. | Overall project structure and methodology. |
| Use the provided LendingClub dataset, starter notebook, data dictionary, and research paper. | Developed data exploration and preprocessing procedures. | Data cleaning, feature selection, and missing-value handling. |
| Compare machine learning models for loan default prediction. | Implemented logistic regression, random forest, and gradient boosting. | All three classification models. |
| Improve predictive performance and evaluate the models. | Implemented hyperparameter tuning and classification threshold optimization. | AUROC, accuracy, precision, recall, and F1-score. |
| Make the project reproducible according to the assignment requirements. | Created fixed random seeds, relative file paths, and pinned dependencies. | Python pipeline and environment configuration. |
| Organize the final project for GitHub submission. | Generated documentation, results tables, visualizations, and presentation materials. | Repository structure and supporting materials. |

## Manual Contributions

- Selected peer-to-peer lending as the project topic and established the research objectives.
- Developed the original project proposal, including the proposed models, dataset, evaluation metrics, and project timeline.
- Identified borrower income, loan amount, debt-to-income ratio, and credit history as relevant predictive variables.
- Selected a sample size of approximately 50,000 loans to balance computational efficiency and predictive performance.
- Established precision and recall as important evaluation metrics because of the financial consequences of missed defaults and false alarms.
- Gathered the LendingClub dataset, starter notebook, data dictionary, and supporting academic research.
- Organized the GitHub repository and its supporting files according to the assignment requirements.

## Challenges and Limitations

One of the primary challenges was preventing data leakage by excluding variables containing information that would not have been available when a loan originated. Another challenge was addressing class imbalance, since fully paid loans were considerably more common than charged-off loans. The AI agent helped address these issues through feature selection and classification threshold optimization.

Additionally, more complex models did not necessarily produce better results. Logistic regression achieved the highest AUROC despite being simpler than random forest and gradient boosting. This demonstrated the importance of comparing multiple approaches rather than assuming that a more sophisticated algorithm will perform better.

## Reflection

ChatGPT was useful for accelerating the development process, implementing machine learning algorithms, and organizing the project into a reproducible format. It also helped explain technical concepts such as data leakage, class imbalance, hyperparameter tuning, and classification thresholds.

However, AI-generated code requires human oversight to ensure that the methodology is appropriate and the results are reliable. This project demonstrated how AI coding agents can improve productivity while still requiring users to understand the underlying concepts, evaluate the outputs, and exercise independent judgment.
