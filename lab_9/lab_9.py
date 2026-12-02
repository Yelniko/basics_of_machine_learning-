import kagglehub

import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import mutual_info_classif

from sklearn.feature_selection import (
    mutual_info_regression,
)

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

def descriptive_analysis(df, target=None, exclude=None, max_plots=10,
    bins=30, task="auto", mi_sample=10000 ):
    if target is not None and target not in df.columns:
        raise ValueError(f"Target '{target}' not found")

    if task not in ("auto", "classification", "regression"):
        raise ValueError("Invalid task")

    if not df.columns.is_unique:
        raise ValueError("Column names must be unique")

    exclude = list(exclude or [])

    print(f"\nDataset shape: {df.shape}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    overview = pd.DataFrame({
        "Type": df.dtypes.astype(str),
        "Missing": df.isna().sum(),
        "Missing %": df.isna().mean() * 100,
        "Unique": df.nunique()
    })

    print("\nDataset overview:")
    print(overview.round(2))

    ignored = exclude.copy()

    if target is not None:
        ignored.append(target)

    features = df.drop(columns=ignored, errors="ignore")

    numeric = features.select_dtypes(
        include="number"
    ).replace([np.inf, -np.inf], np.nan)

    categorical = features.select_dtypes(
        include=["object", "category", "string", "bool"]
    )

    print("\nNumeric columns:")
    print(numeric.columns.tolist())

    print("\nCategorical columns:")
    print(categorical.columns.tolist())

    statistics = pd.DataFrame()

    if len(numeric.columns) > 0:

        statistics = pd.DataFrame({
            "Mean": numeric.mean(),
            "Median": numeric.median(),
            "Mode": numeric.apply(
                lambda s: (
                    s.mode().iloc[0]
                    if not s.mode().empty
                    else np.nan
                )
            ),
            "Variance": numeric.var(),
            "Std": numeric.std(),
            "Skewness": numeric.skew(),
            "Min": numeric.min(),
            "Max": numeric.max()
        })

        print("\nDescriptive statistics:")
        print(statistics.round(3))

    columns = (
        numeric.columns
        if max_plots is None
        else numeric.columns[:max_plots]
    )

    for col in columns:

        values = numeric[col].dropna()

        if values.empty:
            continue

        mean = values.mean()
        median = values.median()
        std = values.std()
        skew = values.skew()

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(
            values,
            bins=bins,
            color="#4C78A8",
            alpha=0.75,
            edgecolor="white"
        )

        ax.axvline(
            mean,
            color="#E45756",
            linestyle="--",
            label=f"Mean: {mean:.2f}"
        )

        ax.axvline(
            median,
            color="#54A24B",
            linestyle=":",
            label=f"Median: {median:.2f}"
        )

        if pd.notna(std):
            ax.axvspan(
                mean - std,
                mean + std,
                color="#F2CF5B",
                alpha=0.2,
                label=f"Std: {std:.2f}"
            )

        ax.set_title(
            f"{col} | Skewness: {skew:.3f}"
        )

        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")

        ax.legend()
        ax.grid(alpha=0.2)

        plt.tight_layout()
        plt.show()


    for col in categorical.columns:

        print(f"\nCategory distribution: {col}")

        print(
            categorical[col]
            .value_counts(dropna=False)
            .head(10)
        )

    valid_numeric = numeric.loc[
        :,
        numeric.nunique() > 1
    ]

    correlation = valid_numeric.corr(
        method="spearman"
    )

    if correlation.shape[1] >= 2:

        size = min(
            18,
            max(8, len(correlation.columns) * 0.6)
        )

        plt.figure(figsize=(size, size))

        mask = np.triu(
            np.ones_like(correlation, dtype=bool)
        )

        sns.heatmap(
            correlation,
            mask=mask,
            annot=len(correlation.columns) <= 18,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5
        )

        plt.title("Spearman Correlation")

        plt.tight_layout()
        plt.show()

    mi_scores = pd.Series(dtype=float)

    if target is not None:

        data = df.loc[df[target].notna()]

        if mi_sample is not None and len(data) > mi_sample:
            data = data.sample(
                n=mi_sample,
                random_state=42
            )

        X = data.drop(
            columns=ignored,
            errors="ignore"
        ).select_dtypes(
            include=["number", "object", "category", "string", "bool"]
        ).copy()

        y = data[target]

        discrete = []

        for col in X.columns:

            is_categorical = (
                not pd.api.types.is_numeric_dtype(X[col])
                or pd.api.types.is_bool_dtype(X[col])
            )

            if is_categorical:

                X[col] = pd.factorize(
                    X[col].astype("string").fillna("__MISSING__")
                )[0]

            else:

                values = pd.to_numeric(
                    X[col],
                    errors="coerce"
                ).replace([np.inf, -np.inf], np.nan)

                X[col] = values.fillna(
                    values.median()
                    if values.notna().any()
                    else 0
                )

            discrete.append(is_categorical)

        valid = X.nunique() > 1

        discrete = np.array(discrete)[valid.to_numpy()]
        X = X.loc[:, valid]

        if len(X.columns) > 0 and len(y) >= 5 and y.nunique() > 1:

            selected_task = task

            if task == "auto":
                selected_task = (
                    "regression"
                    if (
                        pd.api.types.is_numeric_dtype(y)
                        and y.nunique() > 20
                    )
                    else "classification"
                )

            if selected_task == "classification":

                mi = mutual_info_classif(
                    X,
                    y.astype(str),
                    discrete_features=discrete,
                    random_state=42
                )

            else:

                mi = mutual_info_regression(
                    X,
                    pd.to_numeric(y),
                    discrete_features=discrete,
                    random_state=42
                )

            mi_scores = pd.Series(
                mi,
                index=X.columns
            ).sort_values(ascending=False)

            print("\nMutual Information:")
            print(mi_scores.head(15).round(4))

            mi_scores.head(15).sort_values().plot(
                kind="barh",
                figsize=(10, 6),
                color="#4C78A8"
            )

            plt.title(f"Mutual Information with {target}")
            plt.xlabel("Mutual Information")
            plt.tight_layout()
            plt.show()

    if valid_numeric.shape[1] >= 2:

        plot_data = valid_numeric.dropna()

        if len(plot_data) > 5000:
            plot_data = plot_data.sample(
                n=5000,
                random_state=42
            )

        if not plot_data.empty:
            sns.pairplot(
                plot_data,
                diag_kind="hist",
                plot_kws={
                    "alpha": 0.3,
                    "s": 10
                }
            )

            plt.show()

    return {
        "overview": overview,
        "statistics": statistics,
        "correlation": correlation,
        "mutual_information": mi_scores
    }

def evaluate_kmeans(x, min_k=2, max_k=15):

    results = []

    for k in range(min_k, max_k + 1):

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=42
        )

        labels = model.fit_predict(x)

        results.append({
            "Clusters": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(x, labels),
            "Davies-Bouldin": davies_bouldin_score(x, labels),
            "Calinski-Harabasz": calinski_harabasz_score(x, labels)
        })

    return pd.DataFrame(results)

def visualize_clusters(x, results):

    fig = plt.figure(
        figsize=(7 * len(results), 7)
    )

    for i, (name, labels) in enumerate(results.items(), start=1):

        labels = np.asarray(labels)

        if len(x) != len(labels):
            raise ValueError(f"Invalid labels size for {name}")

        ax = fig.add_subplot(
            1, len(results), i,
            projection="3d"
        )

        clusters = np.unique(labels)
        n_clusters = len(set(labels) - {-1})
        noise = np.sum(labels == -1)

        cmap = plt.get_cmap("tab20", max(n_clusters, 1))

        for cluster in clusters:

            mask = labels == cluster

            ax.scatter(
                x.iloc[mask, 0],
                x.iloc[mask, 1],
                x.iloc[mask, 2],
                color="gray" if cluster == -1 else cmap(int(cluster)),
                label="Noise" if cluster == -1 else f"Cluster {cluster}",
                s=10,
                alpha=0.5
            )

        ax.set_xlabel(x.columns[0])
        ax.set_ylabel(x.columns[1])
        ax.set_zlabel(x.columns[2])

        ax.set_title(
            f"{name}\n"
            f"Clusters: {n_clusters} | Noise: {noise}"
        )

        ax.view_init(elev=25, azim=45)

        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()

def cluster_feature_importance(x, results):

    for name, labels in results.items():

        labels = np.asarray(labels)
        mask = labels != -1

        if len(np.unique(labels[mask])) < 2:
            print(f"\n{name}: Not enough clusters")
            continue

        scores, _ = f_classif(
            x.loc[mask],
            labels[mask]
        )

        importance = pd.Series(
            scores,
            index=x.columns
        ).sort_values(ascending=False)

        print(f"\n{name}")
        print(importance.round(4))

        importance.head(15).sort_values().plot(
            kind="barh",
            figsize=(10, 5),
            title=f"{name} — Feature importance"
        )

        plt.xlabel("F-score")
        plt.tight_layout()
        plt.show()

def main():
    dataset_path = kagglehub.dataset_download("mehmettahiraslan/customer-shopping-dataset")
    csv_files = list(Path(dataset_path).rglob("*.csv"))

    df = pd.read_csv(csv_files[0])
    print(df.head())
    print(df.isnull().sum())

    descriptive_analysis(df, target=None, exclude=["invoice_no", "customer_id"], task="auto")

    print("Unique customers:", df["customer_id"].nunique())
    print("Total records:", len(df))

    print(df.isna().sum())
    print(df.duplicated().sum())
    print(df.describe())

    data = df.copy()

    data["invoice_date"] = pd.to_datetime(
        data["invoice_date"],
        dayfirst=True
    )

    data["year"] = data["invoice_date"].dt.year
    data["month"] = data["invoice_date"].dt.month
    data["day"] = data["invoice_date"].dt.day
    data["weekday"] = data["invoice_date"].dt.dayofweek

    x = data.drop(
        columns=["invoice_no", "customer_id", "invoice_date",  "price"],
        errors="ignore"
    )

    x = pd.get_dummies(x, dtype=float)

    x_sample = x.sample(
        n=10000,
        random_state=42
    )

    models = {
        "KMeans": KMeans(n_clusters=5, init="k-means++", n_init=10, max_iter=300, random_state=42),
        "DBSCAN": DBSCAN(eps=0.5, min_samples=5, metric="euclidean", n_jobs=-1),
        "SpectralClustering": SpectralClustering(n_clusters=3, affinity="nearest_neighbors", n_neighbors=10,
                                                 assign_labels="kmeans", n_init=10, random_state=42, n_jobs=-1),
    }

    result = {}

    for name, model in models.items():
        result[name] = model.fit_predict(x_sample)
        print(result[name])

    visualize_clusters(x_sample, result)

    test = evaluate_kmeans(x_sample)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        "Inertia",
        "Silhouette",
        "Davies-Bouldin",
        "Calinski-Harabasz"
    ]

    for ax, metric in zip(axes.flat, metrics):
        ax.plot(
            test["Clusters"],
            test[metric],
            marker="o"
        )

        ax.set_title(metric)
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel(metric)
        ax.set_xticks(test["Clusters"])
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    for name, labels in result.items():
        data = x_sample.copy()
        data["cluster"] = labels

        print(f"\n{name}")

        print(data.groupby("cluster").mean().round(3))
        print(data.groupby("cluster").std().round(3))
        print(data["cluster"].value_counts().sort_index())

    cluster_feature_importance(x_sample, result)

if __name__ == "__main__":
    main()