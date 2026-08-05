# Customer Segmentation & Customer Retention Strategy using RFM and K-Means

## Executive Summary

Businesses often invest significant marketing budgets without understanding which customers generate the most value or which customers are at risk of leaving. This project uses transactional purchase data to segment customers based on their buying behavior using **RFM (Recency, Frequency, Monetary) Analysis** and **K-Means Clustering**.

The objective is to identify meaningful customer groups, understand purchasing patterns, and provide actionable business recommendations that improve customer retention, marketing effectiveness, and long-term customer value.

---

# Business Problem

Many organizations apply the same marketing strategy to every customer, resulting in:

- Inefficient marketing spend
- Low customer retention
- Missed cross-selling opportunities
- Lack of personalized engagement

Without customer segmentation, businesses cannot effectively prioritize their most valuable customers or identify customers showing early signs of churn.

---

# Business Objectives

- Identify high-value customers.
- Detect customers showing churn behavior.
- Understand customer purchasing patterns.
- Support personalized marketing campaigns.
- Improve customer retention using data-driven insights.

---

# Dataset

**Dataset:** Online Retail Transaction Dataset

The dataset contains historical retail transactions including customer purchasing information.

### Features

- Invoice Number
- Customer ID
- Invoice Date
- Quantity
- Unit Price
- Country

### Derived Features

- Total Revenue
- Recency
- Frequency
- Monetary Value

---

# Tools & Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

# Project Workflow

```
Raw Transaction Data
        │
        ▼
Data Cleaning
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
RFM Analysis
        │
        ▼
Data Scaling
        │
        ▼
K-Means Clustering
        │
        ▼
Cluster Evaluation
        │
        ▼
Business Insights
        │
        ▼
Business Recommendations
```

---

# Methodology

## 1. Data Cleaning

- Removed cancelled transactions
- Removed missing Customer IDs
- Removed invalid quantities and prices
- Converted invoice dates into datetime format
- Created Total Revenue feature

---

## 2. Exploratory Data Analysis

Performed exploratory analysis to understand:

- Revenue distribution
- Purchase frequency
- Customer purchasing behavior
- Country-wise sales
- Customer activity patterns

---

## 3. Feature Engineering

Generated RFM metrics for every customer.

### Recency

Days since the customer's last purchase.

### Frequency

Total number of purchases made.

### Monetary

Total amount spent by the customer.

---

## 4. Customer Segmentation

Applied K-Means Clustering on standardized RFM features.

Cluster quality was evaluated using:

- Elbow Method
- Silhouette Score

Each cluster represents customers with similar purchasing behavior.

---

# Key Business Insights

- A small group of customers contributes a significant share of overall revenue.
- Loyal customers generate the highest long-term business value.
- Several customers show declining purchasing activity, indicating potential churn risk.
- Customer purchasing behavior varies significantly across different segments.
- Customer segmentation enables more targeted and cost-effective marketing strategies.

---

# Customer Personas & Recommended Actions

| Customer Segment | Characteristics | Recommended Action |
|------------------|-----------------|--------------------|
| Champions | Recent, frequent, high spending | VIP rewards and exclusive offers |
| Loyal Customers | Regular repeat purchases | Cross-selling and loyalty campaigns |
| Potential Loyalists | Moderate activity with growth potential | Personalized recommendations |
| At-Risk Customers | Reduced purchase frequency | Retention campaigns and special offers |
| Lost Customers | Long inactivity | Low-cost re-engagement campaigns |

---

# Business Recommendations

- Prioritize retention of high-value customers through loyalty programs.
- Launch personalized campaigns for customers showing early churn signals.
- Reduce blanket promotional campaigns by targeting high-value customer segments.
- Refresh customer segmentation periodically to monitor customer movement between segments.
- Allocate marketing budgets based on customer value rather than treating every customer equally.

---

# Expected Business Impact

The proposed customer segmentation strategy can help organizations:

- Improve customer retention.
- Increase marketing campaign effectiveness.
- Optimize promotional spending.
- Enhance customer lifetime value.
- Support data-driven decision making.

---

# Project Structure

```
Customer-Segmentation-Using-KMeans/

│── Customer_segmentation.ipynb
│── Online_retail.xlsx
│── images/
│── README.md
│── requirements.txt
```

---

# How to Run

1. Clone this repository.

```
git clone https://github.com/lavan2411/Customer-Segmentation-Using-KMeans.git
```

2. Install required libraries.

```
pip install -r requirements.txt
```

3. Open the notebook.

```
jupyter notebook
```

4. Run all cells.

---

# Future Improvements

- Customer Lifetime Value Prediction
- Customer Churn Prediction
- Automated Monthly Customer Segmentation
- Recommendation System
- Interactive Power BI Dashboard

---

# Conclusion

This project demonstrates how combining **RFM Analysis** with **K-Means Clustering** can transform raw transactional data into meaningful customer segments that support marketing, customer retention, and strategic business decisions. By translating analytical findings into actionable recommendations, the project illustrates how machine learning can create measurable business value beyond customer classification alone.
