# %% [markdown]
# # Customer Segmentation Using K-Means Clustering
# 
# ## Objective
# Segment customers based on purchasing behavior using RFM (Recency, Frequency, Monetary) analysis and K-Means clustering.
# 
# ## Dataset
# Online Retail II Dataset
# 
# ## Tools
# - Python
# - Pandas
# - NumPy
# - Matplotlib
# - Seaborn
# - Scikit-learn
# 
# ## Workflow
# 1. Data Loading
# 2. Data Cleaning
# 3. Feature Engineering (RFM)
# 4. Outlier Removal
# 5. Feature Scaling
# 6. Optimal Cluster Selection
# 7. K-Means Clustering
# 8. Cluster Analysis
# 9. Business Recommendations

# %% [markdown]
# ## Importing Necessary Libraries
# In this step, we import all the required libraries for data analysis, visualization, and clustering. These include Pandas for data manipulation, Matplotlib and Seaborn for visualization, and Scikit-learn for machine learning.

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score 

# %% [markdown]
# ## Reading and Exploring the Data
# The dataset is loaded using Pandas. Initial exploration is performed using functions like head() and info() to understand the structure, data types, and basic details of the dataset.

# %%
df = pd.read_excel("online_retail_II.xlsx")
df.head()


# %%
df.info()

# %%
df.describe()

# %% [markdown]
# ##  Data Cleaning
# In this step, missing values, duplicates, and irrelevant data are handled to ensure the dataset is clean and suitable for analysis.

# %%
df.dropna(subset=["Customer ID"],inplace = True)

# %%
df = df[df["Quantity"]>0]
df = df[df["Price"]>0]

# %%
df["Invoice"] = df["Invoice"].astype("str")
df[df["Invoice"].str.match("^\\d{6}$") == True]

# %%
df.isna().count()

# %%
df["StockCode"] = df["StockCode"].astype("str")
df[(df["StockCode"].str.match("^\\d{5}$") == False) & (df["StockCode"].str.match("^\\d{5}[a-zA-Z]+$") == False)]["StockCode"].unique()

# %%
df = df[df['StockCode'].str.isalnum()]
df

# %%
df["SalesLineTotal"] = df["Quantity"] * df['Price']


# %%
df.reset_index(drop=True, inplace=True)
df

# %% [markdown]
# ##  Feature Engineering (RFM Analysis)
# RFM features are created:
# - Recency: Days since last purchase
# - Frequency: Number of transactions
# - Monetary: Total spending
# These features help in understanding customer behavior.

# %%
aggregated_df = df.groupby(by="Customer ID", as_index=False) \
    .agg(
        MonetaryValue=("SalesLineTotal", "sum"),
        Frequency=("Invoice", "nunique"),
        LastInvoiceDate=("InvoiceDate", "max")
    )

aggregated_df.head(5)

# %%
max_invoice_date = aggregated_df["LastInvoiceDate"].max()

aggregated_df["Recency"] = (max_invoice_date - aggregated_df["LastInvoiceDate"]).dt.days

aggregated_df.head(5)

# %%
plt.figure(figsize=(16, 6))
plt.subplot(1, 3, 1)
plt.hist(aggregated_df["MonetaryValue"], bins=10, color='skyblue', edgecolor='black')
plt.title("Monetary Value Distribution")
plt.xlabel("Monetary Value")
plt.ylabel("count")

plt.subplot(1, 3, 2)
plt.hist(aggregated_df["Frequency"], bins=10, color='Red', edgecolor='black')
plt.title("Frequency Distribution")
plt.xlabel("Frequency Value")
plt.ylabel("count")

plt.subplot(1, 3, 3)
plt.hist(aggregated_df["Recency"], bins=10, color='yellow', edgecolor='black')
plt.title("Recency Distribution")
plt.xlabel("Recency Value")
plt.ylabel("count")

# %% [markdown]
# ## Outlier Handling
# 
# Outliers were detected using boxplots and removed using the IQR method to ensure better clustering performance.

# %%
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.boxplot(data=aggregated_df['MonetaryValue'], color='skyblue')
plt.title('Monetary Value Boxplot')
plt.xlabel('Monetary Value')

plt.subplot(1, 3, 2)
sns.boxplot(data=aggregated_df['Frequency'], color='lightgreen')
plt.title('Frequency Boxplot')
plt.xlabel('Frequency')

plt.subplot(1, 3, 3)
sns.boxplot(data=aggregated_df['Recency'], color='salmon')
plt.title('Recency Boxplot')
plt.xlabel('Recency')

plt.tight_layout()
plt.show()

# %%
M_Q1 = aggregated_df["MonetaryValue"].quantile(0.25)
M_Q3 = aggregated_df["MonetaryValue"].quantile(0.75)
M_IQR = M_Q3 - M_Q1
lb_M = M_Q1 - 1.5 * M_IQR
ub_M = M_Q3 + 1.5 * M_IQR
outlier_M = aggregated_df[(aggregated_df["MonetaryValue"] < lb_M) | (aggregated_df["MonetaryValue"] > ub_M)]

# %%
F_Q1 = aggregated_df["Frequency"].quantile(0.25)
F_Q3 = aggregated_df["Frequency"].quantile(0.75)
F_IQR = F_Q3 - F_Q1
lb_F = F_Q1 - 1.5 * F_IQR
ub_F = F_Q3 + 1.5 * F_IQR
outlier_F = aggregated_df[(aggregated_df["Frequency"] < lb_F) | (aggregated_df["Frequency"] > ub_F)]

# %%
clean_df = aggregated_df[~aggregated_df["MonetaryValue"].isin(outlier_M["MonetaryValue"]) & ~aggregated_df["Frequency"].isin(outlier_F["Frequency"])]
clean_df

# %% [markdown]
# ##  Data Scaling
# Since the features have different ranges, scaling is applied using StandardScaler to normalize the data before applying clustering.

# %%
scaler = StandardScaler()

scaled_data = scaler.fit_transform(clean_df[["MonetaryValue", "Frequency", "Recency"]])

scaled_data

# %%
scaled_data_df = pd.DataFrame(scaled_data, index=clean_df.index, columns=("MonetaryValue", "Frequency", "Recency"))

scaled_data_df

# %%
fig = plt.figure(figsize=(8, 8))

ax = fig.add_subplot(projection="3d")

scatter = ax.scatter(scaled_data_df["MonetaryValue"], scaled_data_df["Frequency"], scaled_data_df["Recency"])

ax.set_xlabel('Monetary Value')
ax.set_ylabel('Frequency')
ax.set_zlabel('Recency')

ax.set_title('3D Scatter Plot of Customer Data')

plt.show()

# %% [markdown]
# ## Determining Optimal Number of Clusters
# 
# To identify the optimal number of clusters, both the Elbow Method and Silhouette Score were used.
# 
# - The Elbow Method helps visualize the point where adding more clusters does not significantly improve the model.
# - The Silhouette Score evaluates how well-separated the clusters are.
# 
# Based on these methods, the optimal number of clusters was selected for K-Means clustering.

# %%
max_k = 12

inertia = []
silhoutte_scores = []
k_values = range(2, max_k + 1)

for k in k_values:

    kmeans = KMeans(n_clusters=k, random_state=42, max_iter=1000)

    cluster_labels = kmeans.fit_predict(scaled_data_df)

    sil_score = silhouette_score(scaled_data_df, cluster_labels)

    silhoutte_scores.append(sil_score)

    inertia.append(kmeans.inertia_)

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(k_values, inertia, marker='o')
plt.title('KMeans Inertia for Different Values of k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.xticks(k_values)
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(k_values, silhoutte_scores, marker='o', color='orange')
plt.title('Silhouette Scores for Different Values of k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.xticks(k_values)
plt.grid(True)

plt.tight_layout()
plt.show()


# %% [markdown]
# ##  K-Means Clustering
# K-Means algorithm is applied to segment customers into different clusters based on their RFM values.

# %%
kmeans = KMeans(n_clusters=3, random_state=42, max_iter=1000)

cluster_labels = kmeans.fit_predict(scaled_data_df)

cluster_labels

# %%
clean_df["Cluster"] = cluster_labels

clean_df

# %% [markdown]
# ##  Data Visualization
# Various plots such as violin plots, scatter plots, and 3D visualizations are used to understand the distribution and separation of clusters.

# %%
cluster_colors = {0: '#1f77b4',  # Blue
                  1: '#ff7f0e',  # Orange
                  2: '#2ca02c'}  # Green

colors = clean_df['Cluster'].map(cluster_colors)

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(projection='3d')

scatter = ax.scatter(clean_df['MonetaryValue'], 
                     clean_df['Frequency'], 
                     clean_df['Recency'], 
                     c=colors,  # Use mapped solid colors
                     marker='o')

ax.set_xlabel('Monetary Value')
ax.set_ylabel('Frequency')
ax.set_zlabel('Recency')

ax.set_title('3D Scatter Plot of Customer Data by Cluster')

plt.show()

# %%
plt.figure(figsize=(12, 18))

plt.subplot(3, 1, 1)
sns.violinplot(x=clean_df['Cluster'], y=clean_df['MonetaryValue'], palette=cluster_colors, hue=clean_df["Cluster"])
sns.violinplot(y=clean_df['MonetaryValue'], color='gray', linewidth=1.0)
plt.title('Monetary Value by Cluster')
plt.ylabel('Monetary Value')

plt.subplot(3, 1, 2)
sns.violinplot(x=clean_df['Cluster'], y=clean_df['Frequency'], palette=cluster_colors, hue=clean_df["Cluster"])
sns.violinplot(y=clean_df['Frequency'], color='gray', linewidth=1.0)
plt.title('Frequency by Cluster')
plt.ylabel('Frequency')


plt.subplot(3, 1, 3)
sns.violinplot(x=clean_df['Cluster'], y=clean_df['Recency'], palette=cluster_colors, hue=clean_df["Cluster"])
sns.violinplot(y=clean_df['Recency'], color='gray', linewidth=1.0)
plt.title('Recency by Cluster')
plt.ylabel('Recency')

plt.tight_layout()
plt.show()

# %%
cluster_summary = clean_df.groupby('Cluster').mean()
cluster_summary

# %% [markdown]
# ##  Customer Segmentation
# Clusters are interpreted and labeled as High Value, Medium Value, and Low Value customers based on their behavior.

# %%
cluster_names = {
    0 : 'High Value Customers',
    1 : 'Low Value Customers',  
    2 : 'Medium Value Customers'
}
clean_df['Segment'] = clean_df['Cluster'].map(cluster_names)
clean_df

# %% [markdown]
# ## Marketing Strategy
# Different strategies are assigned to each customer segment:
# - High Value: Loyalty programs and exclusive offers
# - Medium Value: Targeted promotions
# - Low Value: Discounts and re-engagement campaigns

# %%
clean_df['Marketing Strategy'] = clean_df['Segment'].map({
    'High Value Customers': 'Loyalty Programs, Exclusive Offers',  
    'Medium Value Customers': 'Targeted Promotions, Personalized Recommendations',
    'Low Value Customers': 'Re-engagement Campaigns, Discounts'
})
clean_df

# %%
cluster_counts = clean_df['Segment'].value_counts()
clean_df["MonetaryValue per 100 Dollars"] = clean_df["MonetaryValue"] / 100.00
feature_means = clean_df.groupby('Segment')[['Recency', 'Frequency', 'MonetaryValue per 100 Dollars']].mean()

fig, ax1 = plt.subplots(figsize=(12, 8))

sns.barplot(x=cluster_counts.index, y=cluster_counts.values, ax=ax1, palette='viridis', hue=cluster_counts.index)
ax1.set_ylabel('Number of Customers', color='b')
ax1.set_title('Cluster Distribution with Average Feature Values')

ax2 = ax1.twinx()

sns.lineplot(data=feature_means, ax=ax2, palette='Set2', marker='o')
ax2.set_ylabel('Average Value', color='g')

plt.show()

# %% [markdown]
# ## Business Insights
# 1. High-Value Customers:
# 
#         Customers in this segment have purchased recently, buy frequently, and spend the most.
#         They contribute a significant portion of total revenue despite representing a smaller percentage of customers.
#         Business Action: Offer loyalty programs, VIP memberships, exclusive product launches, and personalized recommendations to improve retention.
# 2. Medium-Value Customers:
# 
#         These customers purchase occasionally and have moderate spending habits.
#         They have strong potential to become high-value customers with the right engagement.
#         Business Action: Send personalized offers, cross-selling recommendations, and seasonal promotions to increase purchase frequency.
# 3. Low-Value / At-Risk Customers:
# 
#         These customers haven't purchased recently and contribute relatively low revenue.
#         They may be inactive or close to churning.
#         Business Action: Launch win-back campaigns, discount coupons, reminder emails, or limited-time offers to re-engage them.
# 4. Revenue Optimization:
# 
#         Customer segmentation helps allocate marketing budgets efficiently instead of sending the same campaign to every customer.
#         Personalized campaigns generally improve marketing ROI and customer satisfaction.
# 5. Customer Retention:
# 
#         Retaining existing high-value customers is often more cost-effective than acquiring new customers.
#         Early identification of at-risk customers enables proactive retention strategies.
# 6. Data-Driven Decision Making:
# 
#         RFM analysis combined with K-Means clustering transforms raw transaction data into actionable customer segments.
#         These insights help marketing and sales teams make targeted decisions rather than relying on assumptions.

# %% [markdown]
# ## Conclusion :
# 
# Successfully segmented customers into three distinct groups using RFM analysis and K-Means clustering.
# 
# Key outcomes:
# - Identified High, Medium, and Low Value customers.
# - Enabled targeted marketing strategies.
# - Improved customer retention opportunities.
# - Demonstrated the application of unsupervised machine learning for business decision-making.


