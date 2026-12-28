from abc import ABC, abstractmethod
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cxplain.errors import (
    InconsistentNamingError,
    NonExistingRelevanceError,
    NotFittedError,
)

# TODO remove code duplication in plotting of relevance scores
# TODO support for different data types (categorical)

type IndexType = str | list[str] | list[int] | pd.Index | None


@dataclass(frozen=True, slots=True)
class _AggregatedRelevance:
    """Store relevance aggregated by cluster and across all observations."""

    cluster_relevance: pd.DataFrame
    global_relevance: pd.Series


def _relevance_equal(
    left: pd.Series | pd.DataFrame,
    right: pd.Series | pd.DataFrame,
) -> bool:
    """Compare ordered relevance labels and values with symmetric tolerance.

    Finite values use NumPy's default-style absolute and relative tolerances,
    evaluated against their maximum magnitude. Matching signed infinities are
    equal. NaNs are unequal, including a NaN compared with itself.
    """
    if type(left) is not type(right) or left.shape != right.shape:
        return False
    if not left.index.equals(right.index):
        return False
    if isinstance(left, pd.DataFrame) and not left.columns.equals(right.columns):
        return False
    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    equal = np.equal(left_values, right_values)
    finite = np.isfinite(left_values) & np.isfinite(right_values)
    left_finite = left_values[finite]
    right_finite = right_values[finite]
    with np.errstate(over="ignore"):
        equal[finite] = np.abs(left_finite - right_finite) <= (
            1e-8 + 1e-5 * np.maximum(np.abs(left_finite), np.abs(right_finite))
        )
    return bool(equal.all())


def color_mapping(value: float):
    if value >= 0:
        return "green"
    else:
        return "red"


@dataclass()
class GlobalExplainedClustering:
    """
    A class for representing global clustering explanations.

    Attributes:
        global_relevance (pd.Series): A Pandas Series containing global feature relevance scores.

    Methods:
        - __eq__(self, other) -> bool:
            Checks if two instances of GlobalExplainedClustering are equal.

        - show_global_relevance(self):
            Visualizes global feature relevance using a bar plot.

    Example:

    >>> import pandas as pd
    >>> # Create a GlobalExplainedClustering instance with global feature relevance
    >>> global_relevance = pd.Series([0.3, 0.5, 0.2], index=["feature_A", "feature_B", "feature_C"])
    >>> global_explanation = GlobalExplainedClustering(global_relevance)
    >>> # Check if two instances of GlobalExplainedClustering are equal
    >>> another_global_relevance = pd.Series([0.5, 0.5, 0.2], index=["feature_A", "feature_B", "feature_C"])
    >>> another_global_explanation = GlobalExplainedClustering(another_global_relevance)
    >>> global_explanation == another_global_explanation
    ... False
    >>> # Visualize global feature relevance
    >>> global_explanation.show_global_relevance()
    """

    global_relevance: pd.Series

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GlobalExplainedClustering):
            return False
        return _relevance_equal(self.global_relevance, other.global_relevance)

    def show_global_relevance(self):
        """
        Visualizes global feature relevance using a bar plot.

        Example:

        >>> # Create a GlobalExplainedClustering instance with global feature relevance
        >>> global_relevance = pd.Series([0.3, 0.5, 0.2], index=["A", "B", "C"])
        >>> global_explanation = GlobalExplainedClustering(global_relevance)
        >>> # Visualize global feature relevance
        >>> global_explanation.show_global_relevance()
        """
        global_df = pd.DataFrame(self.global_relevance).reset_index(drop=False)
        sns.barplot(
            x=0,
            y="index",
            data=global_df,
            orient="h",
            palette=[color_mapping(value) for value in self.global_relevance.values],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Feature")
        plt.title("Global feature importance")
        plt.show()


@dataclass()
class ClusterExplainedClustering:
    """
    A class for representing cluster-specific clustering explanations.

    Attributes:
        cluster_relevance (pd.DataFrame): A Pandas DataFrame containing cluster feature relevance scores.

    Methods:
        - __eq__(self, other) -> bool:
            Checks if two instances of ClusterExplainedClustering are equal.

        - show_cluster_relevance(self, subset_index):
            Visualizes cluster-wise feature relevance using a heatmap.

        - show_single_feature_relevance(self, feature, subset_index):
            Visualizes feature importance scores for a single feature across clusters using a bar plot.

        - show_single_cluster_relevance(self, cluster_index):
            Visualizes feature importance scores for a single cluster using a bar plot.

    Example:

    >>> # Create a ClusterExplainedClustering instance with cluster feature relevance
    >>> cluster_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.3, 0.5, 0.2],
    ...     'feature_B': [0.2, 0.4, 0.6],
    ...     'feature_C': [0.4, 0.2, 0.5],
    ...     'assigned_clusters': [0, 1, 2]
    ... })
    >>> cluster_relevance_data.set_index('assigned_clusters', inplace=True)
    >>> cluster_explanation = ClusterExplainedClustering(cluster_relevance_data)
    >>> # Check if two instances of ClusterExplainedClustering are equal
    >>> another_cluster_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.4, 0.4, 0.2],
    ...     'feature_B': [0.3, 0.3, 0.5],
    ...     'feature_C': [0.2, 0.1, 0.6],
    ...     'assigned_clusters': [0, 1, 2]
    ... })
    >>> another_cluster_relevance_data.set_index('assigned_clusters', inplace=True)
    >>> another_cluster_explanation = ClusterExplainedClustering(another_cluster_relevance_data)
    >>> cluster_explanation == another_cluster_explanation
    ... False
    >>> # Visualize cluster-wise feature relevance
    >>> cluster_explanation.show_cluster_relevance()
    >>> # Visualize feature importance scores for a single feature across clusters
    >>> cluster_explanation.show_single_feature_relevance("feature_A")
    >>> # Visualize feature importance scores for a single cluster
    >>> cluster_explanation.show_single_cluster_relevance(2)
    """

    cluster_relevance: pd.DataFrame

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClusterExplainedClustering):
            return False
        return _relevance_equal(self.cluster_relevance, other.cluster_relevance)

    def show_cluster_relevance(self, subset_index: IndexType = None):
        """
        Visualizes cluster-wise feature relevance using a heatmap.

        Args:
            subset_index: Optional list of cluster indices to subset the data.

        Example:

        >>> # Visualize cluster-wise feature relevance
        >>> cluster_explanation.show_cluster_relevance([0, 1])
        """
        relevances_to_plot = (
            self.cluster_relevance.T[subset_index].T
            if subset_index
            else self.cluster_relevance
        )
        sns.heatmap(relevances_to_plot, center=0, cmap="RdYlGn")
        # plt.title("Clusterwise feature importance scores")
        plt.xlabel("Feature")
        plt.ylabel("Cluster")
        plt.show()

    def show_single_feature_relevance(
        self, feature: str, subset_index: IndexType = None
    ):
        """
        Visualizes feature importance scores for a single feature across clusters using a bar plot.

        Args:
            feature: The name of a feature.
            subset_index: Optional list of cluster indices to subset the data.

        Example:

        >>> # Visualize feature importance scores for a single feature across clusters
        >>> cluster_explanation.show_single_feature_relevance("feature_A", [0, 1, 2])
        """
        feature_importance = (
            self.cluster_relevance.loc[subset_index, [feature]]  # type: ignore
            if subset_index
            else self.cluster_relevance[[feature]]
        )
        sns.barplot(
            x=feature,
            y="assigned_clusters",
            data=feature_importance.reset_index(drop=False),
            orient="h",
            palette=[color_mapping(value) for value in feature_importance.values],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Cluster")
        plt.title(f"Importance for feature: {feature}")
        plt.show()

    def show_single_cluster_relevance(self, cluster_index: int):
        """
        Visualizes feature importance scores for a single cluster using a bar plot.

        Args:
            cluster_index: The index of the cluster.

        Example:

        >>> # Visualize feature importance scores for a single cluster
        >>> cluster_explanation.show_single_cluster_relevance(2)
        """
        observation_importance = self.cluster_relevance.loc[
            [cluster_index], :
        ].reset_index(drop=True)
        sns.barplot(
            x=0,
            y="index",
            data=observation_importance.T.reset_index(drop=False),
            orient="h",
            palette=[
                color_mapping(value)
                for value in observation_importance.iloc[0, :].values
            ],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Feature")
        plt.title(f"Importance for Cluster: {cluster_index}")
        plt.show()


@dataclass()
class PointwiseExplainedClustering:
    """
    A class for representing pointwise clustering explanations.

    Attributes:
        pointwise_relevance (pd.DataFrame): A Pandas DataFrame containing pointwise feature relevance scores.

    Methods:
        - __eq__(self, other) -> bool:
            Checks if two instances of PointwiseExplainedClustering are equal.

        - show_pointwise_relevance(self, subset_index):
            Visualizes pointwise feature relevance using a heatmap.

        - show_single_feature_relevance(self, feature: str, subset_index):
            Visualizes feature importance scores for a single feature across observations using a bar plot.

        - show_single_observation_relevance(self, observation_index):
            Visualizes feature importance scores for a single observation using a bar plot.

    Example:

    >>> # Create a PointwiseExplainedClustering instance with pointwise feature relevance
    >>> pointwise_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.3, 0.5, 0.2],
    ...     'feature_B': [0.2, 0.4, 0.6],
    ...     'feature_C': [0.4, 0.2, 0.5]
    ... })
    >>> pointwise_explanation = PointwiseExplainedClustering(pointwise_relevance_data)
    >>> # Check if two instances of PointwiseExplainedClustering are equal
    >>> another_pointwise_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.4, 0.4, 0.2],
    ...     'feature_B': [0.3, 0.3, 0.5],
    ...     'feature_C': [0.2, 0.1, 0.6]
    ... })
    >>> another_pointwise_explanation = PointwiseExplainedClustering(another_pointwise_relevance_data)
    >>> pointwise_explanation == another_pointwise_explanation
    ... False
    >>> # Visualize pointwise feature relevance
    >>> pointwise_explanation.show_pointwise_relevance()
    >>> # Visualize feature importance scores for a single feature across observations
    >>> pointwise_explanation.show_single_feature_relevance("feature_A")
    >>> # Visualize feature importance scores for a single observation
    >>> pointwise_explanation.show_single_observation_relevance(2)
    """

    pointwise_relevance: pd.DataFrame

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointwiseExplainedClustering):
            return False
        return _relevance_equal(self.pointwise_relevance, other.pointwise_relevance)

    def show_pointwise_relevance(self, subset_index: IndexType = None):
        """
        Visualizes pointwise feature relevance using a heatmap.

        Args:
            subset_index: Optional list of observation indices to subset the data.

        Example:

        >>> # Visualize pointwise feature relevance
        >>> pointwise_explanation.show_pointwise_relevance([0, 1, 2])
        """
        relevances_to_plot = (
            self.pointwise_relevance.loc[subset_index, :]  # type: ignore
            if subset_index
            else self.pointwise_relevance
        )
        sns.heatmap(relevances_to_plot, center=0, cmap="RdYlGn")
        plt.title("Point-wise feature importance scores")
        plt.xlabel("Feature")
        plt.ylabel("Observation")
        plt.show()

    def show_single_feature_relevance(
        self, feature: str, subset_index: IndexType = None
    ):
        """
        Visualizes feature importance scores for a single feature across observations using a bar plot.

        Args:
            feature: The name of the feature.
            subset_index: Optional list of observation indices to subset the data.

        Example:

        >>> # Visualize feature importance scores for a single feature across observations
        >>> pointwise_explanation.show_single_feature_relevance("FeatureA", [0, 1, 2])
        """
        feature_importance = (
            self.pointwise_relevance.loc[subset_index, [feature]]  # type: ignore
            if subset_index
            else self.pointwise_relevance[[feature]]
        )
        sns.barplot(
            x=feature,
            y="index",
            data=feature_importance.reset_index(drop=False),
            orient="h",
            palette=[color_mapping(value) for value in feature_importance.values],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Observation")
        plt.title(f"Importance for feature: {feature}")
        plt.show()

    def show_single_observation_relevance(self, observation_index: int):
        """
        Visualizes feature importance scores for a single observation using a bar plot.

        This method generates a bar plot to visualize feature importance scores for a single observation.

        Args:
            observation_index: The index of the observation.

        Example:

        >>> # Visualize feature importance scores for a single observation
        >>> pointwise_explanation.show_single_observation_relevance(2)
        """
        observation_importance = self.pointwise_relevance.loc[observation_index, :]
        sns.barplot(
            x=observation_index,
            y="index",
            data=observation_importance.T.reset_index(drop=False),
            orient="h",
            palette=[color_mapping(value) for value in observation_importance.values],
        )
        plt.xlabel("Feature importance")
        plt.ylabel("Feature")
        plt.title(f"Importance for observation: {observation_index}")
        plt.show()


class ExplainedClustering:
    """
    This class is used to represent clustering explanations, including global, pointwise, and cluster feature relevance.

    Methods:
        - __eq__(self, other) -> bool:
            Checks if two instances of ExplainedClustering are equal.

        - pointwise_relevance(self) -> Optional[PointwiseExplainedClustering]:
            Returns the pointwise feature relevance, if available.

        - cluster_relevance(self) -> Optional[ClusterExplainedClustering]:
            Returns the cluster feature relevance, if available.

        - global_relevance(self) -> GlobalExplainedClustering:
            Returns the global feature relevance.

        - pointwise_relevance_df(self) -> Optional[pd.DataFrame]:
            Returns the pointwise feature relevance as a DataFrame, if available.

        - cluster_relevance_df(self) -> Optional[pd.DataFrame]:
            Returns the cluster feature relevance as a DataFrame, if available.

        - global_relevance_df(self) -> pd.Series:
            Returns the global feature relevance as a Series.

        - show_pointwise_relevance(self, subset_index):
            Visualizes pointwise feature relevance using a heatmap.

        - show_pointwise_relevance_for_feature(self, feature: str, subset_index):
            Visualizes feature importance scores for a single feature across observations using a bar plot.

        - show_pointwise_relevance_for_observation(self, observation_index):
            Visualizes feature importance scores for a single observation using a bar plot.

        - show_cluster_relevance(self, subset_index):
            Visualizes cluster-wise feature relevance using a heatmap.

        - show_cluster_relevance_for_feature(self, feature, subset_index):
            Visualizes feature importance scores for a single feature across clusters using a bar plot.

        - show_cluster_relevance_for_cluster(self, cluster_index):
            Visualizes feature importance scores for a single cluster using a bar plot.

        - show_global_relevance(self):
            Visualizes global feature relevance using a bar plot.

    Example:

    >>> # Create an ExplainedClustering instance with global and pointwise feature relevance
    >>> global_relevance = pd.Series([0.3, 0.5, 0.2], index=["feature_A", "feature_B", "feature_C"])
    >>> pointwise_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.3, 0.5, 0.2],
    ...     'feature_B': [0.2, 0.4, 0.6],
    ...     'feature_C': [0.4, 0.2, 0.5]
    ... })
    >>> explained_clustering = ExplainedClustering(global_relevance, pointwise_relevance_data)
    >>> # Check if two instances of ExplainedClustering are equal
    >>> another_global_relevance = pd.Series([0.4, 0.5, 0.2], index=["feature_A", "feature_B", "feature_C"])
    >>> another_pointwise_relevance_data = pd.DataFrame({
    ...     'feature_A': [0.4, 0.4, 0.2],
    ...     'feature_B': [0.3, 0.3, 0.5],
    ...     'feature_C': [0.2, 0.1, 0.6]
    ... })
    >>> another_explained_clustering = ExplainedClustering(another_global_relevance, another_pointwise_relevance_data)
    >>> explained_clustering == another_explained_clustering
    ... False
    >>> # Visualize pointwise feature relevance
    >>> explained_clustering.show_pointwise_relevance()
    >>> # Visualize feature importance scores for a single feature across observations
    >>> explained_clustering.show_pointwise_relevance_for_feature("feature_A")
    >>> # Visualize feature importance scores for a single observation
    >>> explained_clustering.show_pointwise_relevance_for_observation(2)
    """

    def __init__(
        self,
        global_relevance: pd.Series,
        pointwise_relevance: pd.DataFrame | None = None,
        cluster_relevance: pd.DataFrame | None = None,
    ):
        self._pointwise_relevance = (
            PointwiseExplainedClustering(pointwise_relevance)
            if isinstance(pointwise_relevance, pd.DataFrame)
            else None
        )  # type: ignore
        self._cluster_relevance = (
            ClusterExplainedClustering(cluster_relevance)
            if isinstance(cluster_relevance, pd.DataFrame)
            else None
        )  # type: ignore
        self._global_relevance = GlobalExplainedClustering(global_relevance)  # type: ignore

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExplainedClustering):
            return False
        return (
            self._pointwise_relevance == other._pointwise_relevance
            and self._cluster_relevance == other._cluster_relevance
            and self._global_relevance == other._global_relevance
        )

    @property
    def pointwise_relevance(self) -> PointwiseExplainedClustering | None:
        """Returns PointwiseExplainedClustering if it exists."""
        self._check_relevance_exists(self._pointwise_relevance)
        return self._pointwise_relevance

    @property
    def cluster_relevance(self) -> ClusterExplainedClustering | None:
        """Returns ClusterExplainedClustering if it exists."""
        self._check_relevance_exists(self._cluster_relevance)
        return self._cluster_relevance

    @property
    def global_relevance(self) -> GlobalExplainedClustering:
        """Returns GlobalExplainedClustering."""
        return self._global_relevance

    @property
    def pointwise_relevance_df(self) -> pd.DataFrame | None:
        """Returns a dataframe containing the pointwise feature importances if they exist."""
        self._check_relevance_exists(self._pointwise_relevance)
        return self._pointwise_relevance.pointwise_relevance  # type: ignore

    @property
    def cluster_relevance_df(self) -> pd.DataFrame | None:
        """Returns a dataframe containing the cluster-wise feature importances if they exist."""
        self._check_relevance_exists(self._cluster_relevance)
        return self._cluster_relevance.cluster_relevance  # type: ignore

    @property
    def global_relevance_df(self) -> pd.Series:
        """Returns a dataframe containing the global feature importances."""
        return self._global_relevance.global_relevance

    @staticmethod
    def _check_relevance_exists(
        explained_clustering: (
            PointwiseExplainedClustering | ClusterExplainedClustering | None
        ) = None,
    ):
        """
        Check whether the provided clustering expalantion exists

        Args:
            explained_clustering:
                Explained clustering object, which should be checked to exist.

        Raises:
            NonExistingRelevanceError: Raised if provided explained clustering does not exist.
        """
        if not isinstance(
            explained_clustering,
            (PointwiseExplainedClustering, ClusterExplainedClustering),
        ):
            raise NonExistingRelevanceError(
                "The specific relevance score doesn't exist for your explainer!"
            )

    def show_pointwise_relevance(self, subset_index: IndexType = None):
        """
        Visualizes pointwise feature relevance using a heatmap.

        Args:
            subset_index: Optional list of observation indices to subset the data.

        Example:

        >>> # Visualize pointwise feature relevance
        >>> explained_clustering.show_pointwise_relevance([0, 1, 2])
        """
        self.pointwise_relevance.show_pointwise_relevance(subset_index)  # type: ignore

    def show_pointwise_relevance_for_feature(
        self, feature: str, subset_index: IndexType = None
    ):
        """
        Visualizes feature importance scores for a single feature across observations using a bar plot.

        Args:
            feature: The name of the feature.
            subset_index: Optional list of observation indices to subset the data.

        Example:

        >>> # Visualize feature importance scores for a single feature across observations
        >>> explained_clustering.show_pointwise_relevance_for_feature("FeatureA", [0, 1, 2])
        """
        self.pointwise_relevance.show_single_feature_relevance(feature, subset_index)  # type: ignore

    def show_pointwise_relevance_for_observation(self, observation_index: int):
        """
        Visualizes feature importance scores for a single observation using a bar plot.

        Args:
            observation_index: The index of the observation.

        Example:

        >>> # Visualize feature importance scores for a single observation
        >>> explained_clustering.show_pointwise_relevance_for_observation(2)
        """
        self.pointwise_relevance.show_single_observation_relevance(observation_index)  # type: ignore

    def show_cluster_relevance(self, subset_index: IndexType = None):
        """
        Visualizes cluster-wise feature relevance using a heatmap.

        Args:
            subset_index: Optional list of cluster indices to subset the data.

        Example:

        >>> # Visualize cluster-wise feature relevance
        >>> explained_clustering.show_cluster_relevance([0, 1, 2])
        """
        self.cluster_relevance.show_cluster_relevance(subset_index)  # type: ignore

    def show_cluster_relevance_for_feature(
        self, feature: str, subset_index: IndexType = None
    ):
        """
        Visualizes feature importance scores for a single feature across clusters using a bar plot.

        Args:
            feature: The name of the feature.
            subset_index: Optional list of cluster indices to subset the data.

        Example:

        >>> # Visualize feature importance scores for a single feature across clusters
        >>> explained_clustering.show_cluster_relevance_for_feature("FeatureA", [0, 1, 2])
        """
        self.cluster_relevance.show_single_feature_relevance(feature, subset_index)  # type: ignore

    def show_cluster_relevance_for_cluster(self, cluster_index: int):
        """
        Visualizes feature importance scores for a single cluster using a bar plot.

        Args:
            cluster_index: The index of the cluster.

        Example:

        >>> # Visualize feature importance scores for a single cluster
        >>> explained_clustering.show_cluster_relevance_for_cluster(2)
        """
        self.cluster_relevance.show_single_cluster_relevance(cluster_index)  # type: ignore

    def show_global_relevance(self):
        """
        Visualizes global feature relevance using a bar plot.

        Example:

        >>> # Visualize global feature relevance
        >>> explained_clustering.show_global_relevance()
        """
        self.global_relevance.show_global_relevance()


class BaseExplainer(ABC):
    """
    This is the base class for all cluster explainers, providing a common interface and functionality
    for clustering explanation.

    Methods:
        - fit(self): Abstract method for fitting the explainer. Subclasses must implement this method.
        - explain(self): Abstract method for generating cluster explanations. Subclasses must implement this method.
        - fit_explain(self): Convenience method that fits the explainer and immediately generates explanations.

    Attributes:
        - is_fitted (bool): Indicates whether the explainer has been fitted.
    """

    def __init__(self) -> None:
        super().__init__()
        self.is_fitted = False

    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def explain(self) -> ExplainedClustering:
        pass

    def fit_explain(self) -> ExplainedClustering:
        self.fit()
        return self.explain()

    @staticmethod
    def _aggregate_relevance(
        pointwise_scores: pd.DataFrame,
        cluster_predictions,
        absolute: bool = False,
    ) -> _AggregatedRelevance:
        """Aggregate pointwise relevance by assigned cluster and across all observations.

        Args:
            pointwise_scores (pd.DataFrame): Pointwise scores, shape (n_obs, n_features).
            cluster_predictions: Assigned label for each observation, shape (n_obs,).
            absolute (bool): Aggregate absolute scores when true.

        Returns:
            _AggregatedRelevance: Named cluster and global relevance scores.
        """
        aggregation_scores = pointwise_scores.abs() if absolute else pointwise_scores
        cluster_relevance = (
            aggregation_scores.assign(assigned_clusters=cluster_predictions)
            .groupby("assigned_clusters")
            .mean()
        )
        return _AggregatedRelevance(cluster_relevance, aggregation_scores.mean())

    def _check_fitted(self):
        if not self.is_fitted:
            raise NotFittedError("Call fit() before explain().")

    @staticmethod
    def _rename_feature_columns(
        df: pd.DataFrame, num_features: int, feature_names: list[str] | None = None
    ) -> pd.DataFrame:
        """
        This method renames the feature columns in a DataFrame, providing more informative names
        when feature names are provided.

        If no feature names are provided every column is renamed to 'R<column number>'.

        Args:
            df: The DataFrame to rename columns.
            num_features: The number of feature columns.
            feature_names: A list of feature names (if provided).

        Returns:
            pd.DataFrame: The DataFrame with renamed columns.

        Raises:
            InconsistentNamingError: If the number of provided feature names does not match the number of features.

        Example:

        >>> df = pd.DataFrame({0: [1, 2, 3], 1: [4, 5, 6]})
        >>> num_features = 2
        >>> feature_names = ["feature_A", "feature_B"]
        >>> renamed_df = BaseExplainer._rename_feature_columns(df, num_features, feature_names)
        >>> renamed_df
        ...      feature_A  feature_B
        ... 0        1         4
        ... 1        2         5
        ... 2        3         6
        """
        if feature_names and num_features != len(feature_names):
            raise InconsistentNamingError
        return df.rename(
            {
                index_: feature_names[index_] if feature_names else f"R{index_ + 1}"
                for index_ in range(num_features)
            },
            axis=1,
        )
