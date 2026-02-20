# Machine Learning for Data Science

**Author:** Giovanni Contento  
**Course:** Machine Learning for Data Science  
**Date:** November 2024

Comprehensive implementation of fundamental Machine Learning algorithms and techniques including Linear Regression, Classification, Optimization, Non-Parametric Learning, and Ensemble Methods.

## 📋 Project Overview

This project is a complete exploration of core Machine Learning concepts and implementations for data science applications. The notebook covers the entire ML pipeline from theory to practice, including:

- **Regression**: Ordinary Least Squares (OLS), Ridge, Lasso
- **Classification**: Logistic Regression, LDA, QDA, k-NN
- **Optimization**: Gradient Descent, Newton's Method, Coordinate Descent
- **Non-Parametric Learning**: Kernel Methods, RKHS, Local Regression
- **Ensemble Methods**: Bagging, Boosting, Random Forests
- **Model Selection**: Cross-Validation, Regularization

## 📁 Project Structure

```
ML_for_DataScience/
├── README.md                   # Project documentation
└── Machine_Learning.ipynb      # Complete ML implementation notebook
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy jupyter
```

### Running the Notebook

```bash
cd ML_for_DataScience
jupyter notebook Machine_Learning.ipynb
```

## 📚 Topics Covered

### 1. Linear Regression & OLS

**Theory:**
- Ordinary Least Squares (OLS) estimation
- Assumptions: linearity, independence, homoscedasticity, normality
- Geometric interpretation: projection onto column space

**Implementation:**
- Normal equation: β̂ = (X'X)⁻¹X'y
- Residual analysis and diagnostics
- R² and adjusted R² metrics

### 2. Regularized Regression

**Ridge Regression (L2 penalty):**
- β̂_ridge = argmin ||y - Xβ||² + λ||β||²
- Shrinkage towards zero
- Solution: (X'X + λI)⁻¹X'y

**Lasso Regression (L1 penalty):**
- β̂_lasso = argmin ||y - Xβ||² + λ||β||₁
- Feature selection (sparsity)
- Coordinate descent for optimization

**Elastic Net:**
- Combines L1 and L2 penalties
- Balance between Ridge and Lasso

### 3. Classification

**Logistic Regression:**
- Sigmoid function: σ(z) = 1/(1 + e⁻ᶻ)
- Maximum likelihood estimation
- Decision boundaries

**Linear/Quadratic Discriminant Analysis:**
- LDA: shared covariance matrix
- QDA: class-specific covariance matrices
- Bayes optimal classifier

**k-Nearest Neighbors:**
- Non-parametric classifier
- Distance metrics: Euclidean, Manhattan, Minkowski
- Hyperparameter: k (number of neighbors)

### 4. Optimization Algorithms

**Gradient Descent:**
- Batch, Stochastic, Mini-batch variants
- Learning rate scheduling
- Convergence analysis

**Newton's Method:**
- Second-order optimization
- Hessian matrix computation
- Faster convergence near optimum

**Coordinate Descent:**
- Optimize one variable at a time
- Efficient for Lasso and high-dimensional problems

### 5. Non-Parametric Learning

**Kernel Methods:**
- Gaussian kernel: K(x, x') = exp(-||x - x'||²/2σ²)
- Polynomial kernels
- Kernel trick for high-dimensional spaces

**RKHS (Reproducing Kernel Hilbert Space):**
- Representer theorem
- Kernel ridge regression
- Connection to regularization

**Local Regression:**
- k-Nearest Neighbors regression
- Locally weighted regression (LOESS)
- Bandwidth selection

**Splines:**
- Basis function expansion
- Natural cubic splines
- Smoothing splines with roughness penalty

### 6. Ensemble Methods

**Bagging (Bootstrap Aggregating):**
- Bootstrap sampling
- Variance reduction
- Out-of-bag error estimation

**Random Forests:**
- Multiple decision trees
- Feature randomness
- Variable importance measures

**Boosting:**
- AdaBoost algorithm
- Gradient Boosting
- Sequential error correction

## 🔧 Key Implementations

### Model Training Pipeline

```python
1. Data Preprocessing
   - Standardization/Normalization
   - Train/test split
   - Feature engineering

2. Model Selection
   - Cross-validation
   - Hyperparameter tuning
   - Model comparison

3. Evaluation
   - Regression: MSE, RMSE, R², MAE
   - Classification: Accuracy, Precision, Recall, F1, ROC-AUC
```

### Cross-Validation Strategy

- **k-Fold CV**: Standard approach for model evaluation
- **Leave-One-Out CV (LOOCV)**: Computationally expensive but unbiased
- **Stratified CV**: Maintains class proportions in classification

### Regularization Parameter Selection

- **Grid Search**: Exhaustive search over parameter grid
- **Random Search**: Random sampling of parameter space
- **Cross-Validation**: Evaluate each parameter setting

## 📊 Datasets & Applications

The notebook includes implementations on various datasets:
- **Regression**: Housing prices, salary prediction
- **Classification**: Iris, wine quality, binary classification tasks
- **Comparison**: Synthetic data for algorithm comparison

## 📈 Model Performance Analysis

**Bias-Variance Tradeoff:**
- High bias → underfitting
- High variance → overfitting
- Optimal complexity balances both

**Learning Curves:**
- Training vs validation error
- Detect underfitting/overfitting
- Assess if more data helps

**Feature Importance:**
- Coefficient magnitudes in linear models
- Random forest feature importance
- Permutation importance

## 🔍 Key Concepts

### Regularization

Prevents overfitting by adding penalty terms:
- **L1 (Lasso)**: Encourages sparsity (feature selection)
- **L2 (Ridge)**: Shrinks coefficients towards zero
- **Elastic Net**: Combines L1 and L2

### Kernel Trick

Implicitly maps data to high-dimensional space:
```
K(x, x') = ⟨φ(x), φ(x')⟩
```
Enables non-linear decision boundaries without explicit transformation.

### Ensemble Learning

Combine multiple models for better predictions:
- **Bagging**: Parallel, reduces variance
- **Boosting**: Sequential, reduces bias
- **Stacking**: Meta-model combines base models

## 📚 References

- **Hastie, Tibshirani & Friedman**: The Elements of Statistical Learning
- **Bishop**: Pattern Recognition and Machine Learning
- **Murphy**: Machine Learning: A Probabilistic Perspective
- **Scikit-learn Documentation**: [scikit-learn.org](https://scikit-learn.org/)

## 🎯 Key Takeaways

1. **No Free Lunch**: No single algorithm dominates all problems
2. **Regularization is Essential**: Prevents overfitting in complex models
3. **Cross-Validation is Critical**: Proper evaluation requires held-out data
4. **Ensembles Often Win**: Combining models improves robustness
5. **Feature Engineering Matters**: Good features > complex models

## 💡 Extensions & Next Steps

- **Deep Learning**: Neural networks for complex patterns
- **Bayesian Methods**: Probabilistic modeling and uncertainty quantification
- **Online Learning**: Incremental learning from streaming data
- **Interpretability**: SHAP values, LIME for model explanation
- **AutoML**: Automated hyperparameter tuning and model selection

---

**License:** MIT  
**Contact:** For questions or contributions, please open an issue.
