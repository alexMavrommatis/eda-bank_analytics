import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.gridspec as gridspec

#%%
def plot_target_dist(df):
    """Plot graphs related to target distribution churn"""
    fig = plt.figure(figsize=(15, 10))

    plt.subplot(121)
    # Plot a pie plot
    value_counts = df.churn.value_counts()
    plt.pie(value_counts,
            labels= ['No Churn', 'Churn'],
            autopct='%.1f%%',
            radius=1,
            textprops={'fontsize': 20, 'fontweight': 'bold'})
    plt.title('Churn Outcome Pie Chart',
              fontsize=30,
              fontweight='bold')

    plt.subplot(122)
    # Count plot
    t = sns.countplot(x='churn', hue='churn', data = df)
    t.set_xlabel('Churn',
                 fontweight = 'bold',
                 fontsize = 20)
    t.set_ylabel('Count',
                 fontweight = 'bold',
                 fontsize=20)
    plt.title('Churn Outcome Distributions', fontsize=30,
              fontweight='bold')
    plt.tight_layout()

def plot_num_univariate(df, feature):
    """Plot Histogram/KDE+BoxPlot  of a numerical column"""
    bins = 20
    if feature == 'savings':
        bins = [0, 10000, 20000, 30000, 50000, 100000, 250000]
    elif feature == 'age':
        bins = 5

    # Hist + KDE Plot
    plt.figure(figsize=(15, 10))
    plt.suptitle(f'{feature.capitalize()} Analysis',
                 fontsize=30,
                 fontweight='bold', y=0.98)

    # Combined KDE + Histogram
    plt.subplot(211)  # 2 rows, 1 column, position 1 (top)
    sns.histplot(df[feature],
                 kde=True,
                 alpha=0.5,
                 bins=5)
    plt.xlabel(f'{feature.capitalize()}',
               fontsize=20,
               fontweight='bold',
               labelpad=20)
    plt.ylabel('Frequency',
               fontsize=20,
               fontweight='bold',
               labelpad=20)
    plt.title(f'Distribution: {feature.capitalize()}',
              fontsize=25,
              fontweight='bold',
              pad=20)

    # Box Plot
    plt.subplot(212)  # 2 rows, 1 column, position 2 (bottom)
    sns.boxplot(data=df, x=feature)
    plt.xlabel(f'{feature.capitalize()}',
               fontsize=20,
               fontweight='bold',
               labelpad=20)
    # plt.title(f'Box Plot: {feature.capitalize()}',
    #           fontsize=25,
    #           fontweight='bold',
    #           pad=20)
    plt.tight_layout()

def plot_cat_univariate(df, feature):
    """Plots relevant for univariate analysis and categorical features"""

    plt.figure(figsize=(15, 10))
    plt.suptitle(f'{feature.capitalize()} Analysis',
                 fontsize=30,
                 fontweight='bold')

    # Pie chart
    plt.subplot(121)
    df[feature].value_counts() \
        .plot(kind='pie',
              autopct='%1.1f%%',
              colors=sns.color_palette('Set2'))
    plt.title(f'{feature.capitalize()} - Proportion',
              fontsize=30,
              fontweight='bold')
    plt.ylabel('')
    # Bar Plot
    plt.subplot(122)
    sns.countplot(data=df, x=feature)
    plt.xticks(rotation=45)
    plt.xlabel(f'{feature.capitalize()} Status',
               fontsize=20,
               fontweight='bold', )
    plt.ylabel('Count',
               fontsize=20,
               fontweight='bold')
    plt.title(f'{feature.capitalize()}',
              fontsize=25, fontweight='bold')

    plt.tight_layout()


def plot_num_bivariate(df, feature):
    """Plots relevant for bivariate analysis and numerical features"""

    # Age - Churn
    plt.figure(figsize=(16, 10))
    plt.suptitle(f'{feature.capitalize()} Analysis',
                 fontsize=30,
                 fontweight='bold')

    # Combined KDE + Histogram (top - larger)
    plt.subplot(211)  # 2 rows, 1 column, position 1 (top)
    sns.histplot(df[df.churn == 'no'][feature], kde=True, label='No Churn', alpha=0.5, bins=5)
    sns.histplot(df[df.churn == 'yes'][feature], kde=True, label='Churn', alpha=0.5, bins=5)
    plt.xlabel(f'{feature.capitalize()}',
               fontsize=20,
               fontweight='bold')
    plt.ylabel('Frequency',
               fontsize=20,
               fontweight='bold')
    plt.title(f'Distribution: {feature.capitalize()}',
              fontsize=25, fontweight='bold')

    # Box Plot (bottom - smaller)
    plt.subplot(212)  # 2 rows, 1 column, position 2 (bottom)
    sns.boxplot(data=df, y='churn', x=feature ,hue='churn', palette=['lightblue', 'salmon'])
    plt.ylabel('Churn', fontsize=20,
               fontweight='bold',
               labelpad=2)
    plt.xlabel(f'{feature.capitalize()}',
               fontsize=20,
               fontweight='bold')
    plt.title(f'Box Plot: {feature.capitalize()}',
              fontsize=25, fontweight='bold',
              pad=20)

    plt.tight_layout()

def plot_cat_bivariate(df, feature):
    """Plots relevant for bivariate analysis and categorical features"""

    ct = pd.crosstab(df[feature], df['churn'], normalize='index')

    # Plot stacked bar chart
    fig, ax = plt.subplots(figsize=(8, 6))
    ct.plot(kind='bar', stacked=True, color=['lightblue', 'salmon'], ax=ax)

    plt.title(f'Churn Rate by {feature.capitalize()}', fontsize=30, fontweight='bold', pad=20)
    plt.ylabel('Proportion', fontsize=20,
               fontweight='bold',
               labelpad=2)
    plt.xlabel(feature.capitalize(), fontsize=20,
               fontweight='bold',
               labelpad=2)
    plt.legend(title='Churn', labels=['No', 'Yes'], loc='upper right', fontsize=8)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()


def plot_ct_bivariate(df, feature):
    """Plots relevant for bivariate analysis and numerical features
    where these features are divided to specific bins"""

    binning_logic = {
        'age': [18, 25, 35, 45, 100],
        'income': [35000, 55000, 75000, 105000],
        'savings': [0, 7000, 16000, 26000, 60000, 220000],
        'creditscore': [550, 600, 650, 700, 750, 850],
        'loanamount': [15000, 25000, 35000, 45000, 55000],
        'yearswithbank': [1, 5, 10, 25],
    }

    bins=binning_logic[feature]
    temp_series = pd.cut(df[feature], bins=bins)

    # Create crosstab
    analysis = pd.crosstab(temp_series,
                           df['churn'],
                           normalize='index') * 100

    plot_data = analysis.reset_index()

    plot_long = plot_data.melt(id_vars=feature,  # 'income'
                               value_vars=['no', 'yes'], var_name='churn', value_name='percentage')

    plt.figure(figsize=(8, 6))

    # Bar plot
    sns.barplot(data=plot_long,
                x=feature,
                y='percentage',
                hue='churn',
                palette='Pastel1')

    # Formatting
    plt.title(f'Churn % by {feature.capitalize()}',
              fontsize=30,
              fontweight='bold',
              pad=30)
    plt.ylabel('Churn Percentage (%)',fontsize=20,
               fontweight='bold',
               labelpad=30)
    plt.xlabel(f'{feature.capitalize()} Bins', fontsize=20,
               fontweight='bold',
               labelpad=30)
    plt.tick_params(axis='x', rotation=30)
    plt.legend(title='Churn', labels=['No', 'Yes'], loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.show()

def plot_corr_matrix(df, num_cols):
    """Plot the correlation matrix of each feature"""

    corr_matrix = df[num_cols].corr()
    plt.figure(figsize=(30, 20))
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0)
    plt.xticks(rotation=45)
    plt.yticks(rotation=45)
    plt.title('Correlation of Features with Churn',
              fontsize=50,
              fontweight='bold',
              pad=30)
    plt.tight_layout()
    plt.show()

def plot_paired_hist(df, num_cols):
    """Plot the paired histogram of each feature"""

    g = sns.pairplot(
        df[num_cols],
        hue='Churn_Numeric',
        diag_kind='hist',
        plot_kws={'alpha': 0.5}
    )
    g.fig.suptitle('Paired Histogram of Numerical Features with Churn',
                   fontsize=50,
                   fontweight='bold',
                   )
    g.fig.subplots_adjust(top=0.95)
    plt.show()


def make_groups(df):
    """Create Tenure, Age, Loan, Income Groups"""

    # Tenure Groups
    df['TenureGroup'] = pd.cut(
        df['yearswithbank'].copy(),
        bins=[0, 2, 5, 10, df['yearswithbank'].max()],
        labels=['0–2', '3–5', '6–10', '11+'],
        right=True,
        include_lowest=True
    )

    # Age Groups
    df['AgeGroup'] = pd.cut(
        df['age'],
        bins=[18, 25, 35, 45, 55, 65, 100],
        labels=['18–25', '26–35', '36–45', '46–55', '56–65', '65+']
    )


    # Loan Amount Groups
    df['LoanAmountBin'] = pd.qcut(
        df['loanamount'],
        q=3,
        duplicates='drop',
        labels=['Low', 'Medium', 'High']
    )

    # Income Group
    df['IncomeBin'] = pd.qcut(
        df['income'],
        q=3,
        duplicates='drop',
        labels=['Low', 'Medium', 'High']
    )

def plot_pivot_tables(df, feature_x, feature_y):
    """Create Heat maps from pivot tables based on the
    specified groups."""

    pivot_table = df.pivot_table(index=feature_x,
                                 columns=feature_y,
                                 values='Churn_Numeric',
                                 observed=False,
                                 aggfunc='mean')

    plt.figure(figsize=(8, 6))
    # Heatmap
    sns.heatmap(pivot_table,
                annot=True,
                cmap='Reds',
                fmt='.2%')
    plt.title(f'Churn Rate by {feature_x} and {feature_y}',
              fontsize=30,
              fontweight='bold',
              pad=20)
    plt.ylabel(feature_x.capitalize(), fontsize=20, fontweight='bold',labelpad=20)
    plt.xlabel(feature_y.capitalize(), fontsize=20, fontweight='bold',labelpad=20)
    plt.show()
