from abc import ABC, abstractmethod
from numbers import Integral
from typing import cast

import numpy as np
import pandas as pd
from nptyping import NDArray, Shape
from nptyping.typing_ import Floating, Int

from cxplain._validation import (
    validate_centers,
    validate_data,
    validate_feature_names,
    validate_predictions,
)
from cxplain.base_explainer import BaseExplainer, ExplainedClustering
from cxplain.errors import NonExistingXkmFlavourError
from cxplain.metrics import get_distance_metric

# TODO: - Write docstrings
#       - Write Docs
#       - CICD pipeline Github Actions
#       - sphinx Doku einfügen
#       - DataFrame als Input zulassen bei allen Explainern


class XkmExplainer(BaseExplainer):
    """
    Explain clustering results using the eXplainable K-Medoids (XKM) method, as proposed by (TBD).

    Notes:
        Inputs must be nonempty finite real numeric arrays (array-like inputs
        are converted to float64). Predictions are integer center indices.
        Comparative flavours require at least two centers; within_scatter also
        supports a single center. Duplicate and unused centers are allowed.

        Zero-denominator relevance is defined by convention: next_best returns
        zero, while all and scatter_ratio return negative infinity, including
        for zero/zero. Negative infinity is retained in cluster/global means;
        consumers such as plotting or ranking code must handle it explicitly.
        Nonzero denominators use the original formulas without epsilon offsets.

        Set `chunk_size` to process observations in batches. The default `None`
        preserves the existing fit-time distance tensor.

    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_centers (NDArray[Shape["* num_clusters, * num_features"], Floating]): Cluster centers.
        flavour (str): One of "next_best", "all", "within_scatter", or "scatter_ratio".
        distance_metric (str): Distance metric used for calculating feature-wise distances, either "euclidean"
                               or "manhatten".
        cluster_predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        num_features (int): The number of features in the input data.
        feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters,* num_features"], Floating]):
            Feature-wise distance matrix.
        chunk_size (int | None): Maximum observations per batch when chunking is enabled.

    Methods:
        - fit(self):
            Fits the explainer by calculating the feature-wise distance matrix making it ready for use.

        - _calculate_feature_wise_distance_matrix(self)
            -> NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]:
            Calculates the feature-wise distance matrix.

        - _calculate_pointwise_relevance(self) -> pd.DataFrame:
            Computes pointwise feature relevance scores.

        - _calculate_cluster_relevance(self, pointwise_scores) -> pd.DataFrame:
            Computes cluster-wise feature relevance scores based on pointwise scores.

        - _calculate_global_relevance(self, pointwise_scores) -> pd.Series:
            Computes global feature relevance scores based on pointwise scores.

        - explain(self) -> ExplainedClustering:
            Explains clustering results by computing pointwise, cluster, and global feature relevance scores.

    Example:

    >>> # Create an XkmExplainer instance
    >>> data = ...  # Input data for clustering
    >>> cluster_centers = ...  # Cluster centers
    >>> flavour = ...  # Flavour of the XkMedoids method
    >>> distance_metric = ...  # Distance metric for calculating feature-wise distances
    >>> cluster_predictions = ...  # Cluster predictions for the input data
    >>> feature_names = ...  # Optional list of feature names
    >>> explainer = XkmExplainer(data, cluster_centers, flavour, distance_metric,
    ...                          cluster_predictions, feature_names=feature_names)
    >>> # Fit the explainer
    >>> explainer.fit()
    >>> # Explain clustering results
    >>> explained_result = explainer.explain()
    """

    def __init__(
        self,
        data: NDArray[Shape["* num_obs, * num_features"], Floating],  # type: ignore
        cluster_centers: NDArray[Shape["* num_clusters, * num_features"], Floating],  # type: ignore
        flavour: str,
        distance_metric: str,
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        feature_names: list[str] | None = None,
        chunk_size: int | None = None,
    ):
        super().__init__()
        if chunk_size is not None and (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, Integral)
            or chunk_size <= 0
        ):
            raise ValueError("chunk_size must be a positive integer or None")
        self.flavour = _get_xkm_flavour(flavour)
        self.chunk_size = int(chunk_size) if chunk_size is not None else None
        self.distance_metric = distance_metric
        get_distance_metric(distance_metric)
        self.data = validate_data(data)
        self.cluster_centers = validate_centers(
            cluster_centers,
            self.data.shape[1],
            min_clusters=1 if isinstance(self.flavour, XkmWithinScatterFlavour) else 2,
        )
        self.cluster_predictions = validate_predictions(
            cluster_predictions, self.data.shape[0], self.cluster_centers.shape[0]
        )
        self.feature_wise_distance_matrix = None
        self.num_features = self.data.shape[1]
        self.feature_names = validate_feature_names(feature_names, self.num_features)

    def _calculate_feature_wise_distance_matrix(
        self,
    ) -> NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]:  # type: ignore
        """
        Calculates the feature-wise distance matrix of every feature of every observation to
        the corresponding feature coordinate of every cluster.

        Returns:
            NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]: A distance tensor of shape
                                                                                   num_observations x num_clusters x
                                                                                   num_features.

        Example:

        >>> # Calculate the feature-wise distance matrix
        >>> feature_wise_distance_matrix = explainer._calculate_feature_wise_distance_matrix()
        """

        distance_metric = get_distance_metric(self.distance_metric)
        return distance_metric.calculate(
            self.cluster_centers[None, :, :], self.data[:, None, :]
        )

    def _calculate_assigned_feature_wise_distances(self) -> NDArray:
        distance_metric = get_distance_metric(self.distance_metric)
        assigned_centers = self.cluster_centers[self.cluster_predictions]
        return distance_metric.calculate(assigned_centers, self.data)

    def _calculate_pointwise_relevance(self) -> pd.DataFrame:
        """
        Computes pointwise feature relevance scores based on the XKM method.

        Returns:
            pd.DataFrame: Pointwise feature relevance scores.

        Example:

        >>> # Compute pointwise feature relevance scores
        >>> pointwise_relevance = explainer._calculate_pointwise_relevance()
        """
        if self.chunk_size is None:
            pointwise_scores = self.flavour._calculate_pointwise_relevance(
                cast(NDArray, self.feature_wise_distance_matrix),
                self.cluster_predictions,  # type: ignore
            )
        else:
            pointwise_scores = self._calculate_chunked_pointwise_relevance()
        return pointwise_scores.pipe(
            self._rename_feature_columns, self.num_features, self.feature_names
        )

    def _calculate_chunked_pointwise_relevance(self) -> pd.DataFrame:
        """Calculate pointwise relevance one observation batch at a time.

        Cluster counts come from the full prediction vector because within-scatter
        and scatter-ratio formulas depend on totals across the complete data set.

        Returns:
            pd.DataFrame: Pointwise feature relevance scores for all observations.
        """
        assert self.chunk_size is not None
        distance_metric = get_distance_metric(self.distance_metric)
        cluster_counts = np.bincount(
            self.cluster_predictions, minlength=self.cluster_centers.shape[0]
        )
        chunks = []
        for start in range(0, self.data.shape[0], self.chunk_size):
            stop = min(start + self.chunk_size, self.data.shape[0])
            data_chunk = self.data[start:stop]
            prediction_chunk = self.cluster_predictions[start:stop]
            if isinstance(self.flavour, XkmWithinScatterFlavour):
                assigned_centers = self.cluster_centers[prediction_chunk]
                distance_chunk = distance_metric.calculate(assigned_centers, data_chunk)
            else:
                distance_chunk = distance_metric.calculate(
                    self.cluster_centers[None, :, :], data_chunk[:, None, :]
                )
            chunks.append(
                self.flavour._calculate_pointwise_relevance(
                    distance_chunk, prediction_chunk, cluster_counts
                )
            )
        return pd.concat(chunks, ignore_index=True)

    def _calculate_cluster_relevance(
        self, pointwise_scores: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Computes cluster-wise feature relevance scores based on pointwise scores.

        Args:
            pointwise_scores: Pointwise feature relevance scores.

        Returns:
            pd.DataFrame: Cluster-wise feature relevance scores.

        Example:

        >>> # Compute cluster-wise feature relevance scores
        >>> cluster_relevance = explainer._calculate_cluster_relevance(pointwise_scores)
        """
        return self._aggregate_relevance(
            pointwise_scores, self.cluster_predictions
        ).cluster_relevance

    def _calculate_global_relevance(self, pointwise_scores: pd.DataFrame) -> pd.Series:
        """
        Computes global feature relevance scores based on pointwise scores.

        Args:
            pointwise_scores: Pointwise feature relevance scores.

        Returns:
            pd.Series: Global feature relevance scores.

        Example:

        >>> # Compute global feature relevance scores
        >>> global_relevance = explainer._calculate_global_relevance(pointwise_scores)
        """
        return self._aggregate_relevance(
            pointwise_scores, self.cluster_predictions
        ).global_relevance

    def fit(self):
        """
        Fits the explainer by calculating the feature-wise distance matrix making it ready for use.

        Chunked explainers skip the full distance tensor and calculate each batch during explanation.

        Example:

        >>> # Fit the explainer
        >>> explainer.fit()
        """
        if not self.is_fitted:
            if self.chunk_size is not None:
                self.feature_wise_distance_matrix = None
            elif isinstance(self.flavour, XkmWithinScatterFlavour):
                self.feature_wise_distance_matrix = (
                    self._calculate_assigned_feature_wise_distances()
                )
            else:
                self.feature_wise_distance_matrix = (
                    self._calculate_feature_wise_distance_matrix()
                )
            self.is_fitted = True
        return self

    def explain(self) -> ExplainedClustering:
        """
        Explains clustering results by computing pointwise, cluster, and global feature relevance scores.

        Returns:
            ExplainedClustering: An instance of ExplainedClustering containing feature relevance scores.

        Example:

        >>> # Explain clustering results
        >>> explained_result = explainer.explain()
        """
        self._check_fitted()
        pointwise_relevance = self._calculate_pointwise_relevance()
        cluster_relevance = self._calculate_cluster_relevance(
            pointwise_scores=pointwise_relevance
        )
        global_relevance = self._calculate_global_relevance(
            pointwise_scores=pointwise_relevance
        )

        return ExplainedClustering(
            pointwise_relevance=pointwise_relevance,
            cluster_relevance=cluster_relevance,
            global_relevance=global_relevance,
        )


def _get_xkm_flavour(flavour: str, **_kwargs: object) -> "BaseXkmFlavour":
    """
    Factory method for getting each flavour of Xkm.

    Args:
        flavour: The desired flavour of Xkm, either 'next_best' or 'all'.

    Returns:
        BaseXkmFlavour: An instance of the specified Xkm flavour.

    Raises:
        NonExistingXkmFlavourError: If the specified flavour does not exist.

    Example:

    >>> # Get an instance of the "next_best" Xkm flavour
    >>> xkm_flavour = _get_xkm_flavour("next_best")
    >>> # Get an instance of the "all" Xkm flavour
    >>> xkm_flavour = _get_xkm_flavour("all")
    >>> # Attempt to get an instance of a non-existing Xkm flavour (Raises an error)
    >>> xkm_flavour = _get_xkm_flavour("invalid_flavour")
    """
    if flavour == "next_best":
        return XkmNextBestFlavour()
    if flavour == "all":
        return XkmAllFlavour()
    if flavour == "within_scatter":
        return XkmWithinScatterFlavour()
    if flavour == "scatter_ratio":
        return XkmScatterRatioFlavour()
    else:
        raise NonExistingXkmFlavourError(f"Unknown XKM flavour {flavour!r}.")


class BaseXkmFlavour(ABC):
    """
    Base class for different Xkm Flavours.

    This is an abstract base class for different flavours of the eXplainable k-medoids (Xkm) method.
    Subclasses should implement the _calculate_pointwise_relevance method to calculate pointwise feature relevance.

    Methods:
        - _calculate_pointwise_relevance(cls) -> pd.DataFrame:
            Abstract method to calculate pointwise feature relevance based on the XKM flavour.
    """

    @abstractmethod
    def _calculate_pointwise_relevance(
        self,
        feature_wise_distance_matrix: NDArray,
        cluster_predictions: NDArray,
        cluster_counts: NDArray | None = None,
    ) -> pd.DataFrame:
        pass


class XkmNextBestFlavour(BaseXkmFlavour):
    """
    This class calculates pointwise feature relevance for k-medoids clustering by finding the "next best"
    alternative cluster for each feature and observation.

    Methods:
        - _best_calc(
            feature_wise_distance_matrix, cluster_predictions) -> Tuple[NDArray, NDArray]:
            Find the "next best" alternative clusters for each feature and observation.

        - _calculate_pointwise_relevance(feature_wise_distance_matrix, cluster_predictions) -> pd.DataFrame:
            Calculate pointwise feature relevance using the distance to the "next best" cluster
            for each feature and observation.

    Example:

    >>> # Create an instance of XkmNextBestFlavour
    >>> xkm_flavour = XkmNextBestFlavour()
    >>> # Calculate pointwise feature relevance using the "Next Best" method
    >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
    ...     feature_wise_distance_matrix, cluster_predictions
    ... )
    """

    @staticmethod
    def _best_calc(
        feature_wise_distance_matrix: NDArray[
            Shape["* num_obs, * num_clusters, * num_features"], Floating  # type: ignore
        ],
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
    ) -> tuple[NDArray, NDArray]:  # TODO: needs refactoring
        """
        Find the "next best" alternative clusters for each feature and observation.

        Args:
            feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]):
                Feature-wise distance matrix of every feature to every cluster for each observation.
            cluster_predictions (NDArray[Shape["* num_obs"], Int]):
                Assigned clusters for each observation.

        Returns:
            Tuple[NDArray, NDArray]: A tuple of two NDArrays, where the first contains the feature-based distances
            to the assigned cluster and the second contains the feature-based distances
            to the "next best" alternative cluster.
        """
        distance_matrix = np.asarray(feature_wise_distance_matrix, dtype=float)

        num_obs, num_clusters = distance_matrix.shape[0], distance_matrix.shape[1]
        obs_indices = np.arange(num_obs)

        # feature-wise distances of every observation to its assigned cluster
        fb_distance_to_assigned = distance_matrix[obs_indices, cluster_predictions, :]

        # reduce over only the non-assigned clusters, avoiding a masked copy of the
        # full distance tensor; the per-feature minimum is the "next best" distance
        keep_mask = np.arange(num_clusters)[None, :] != cluster_predictions[:, None]
        fb_distance_to_best_alternative = distance_matrix.min(
            axis=1, where=keep_mask[:, :, None], initial=np.inf
        )

        return fb_distance_to_assigned, fb_distance_to_best_alternative

    def _calculate_pointwise_relevance(
        self,
        feature_wise_distance_matrix: NDArray[
            Shape["* num_obs, * num_clusters, * num_features"], Floating  # type: ignore
        ],
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        cluster_counts: NDArray | None = None,
    ) -> pd.DataFrame:  # TODO: needs refactoring
        """
        Calculate pointwise feature relevance using the distance to the
        "next best" cluster for each feature and observation.

        Args:
            feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]):
                Feature-wise distance matrix of every feature to every cluster for each observation.
            cluster_predictions (NDArray[Shape["* num_obs"], Int]):
                Assigned clusters for each observation.

        Returns:
            pd.DataFrame: A DataFrame containing pointwise feature relevance scores.

        Example:

        >>> # Create an instance of XkmNextBestFlavour
        >>> xkm_flavour = XkmNextBestFlavour()
        >>> # Prepare feature-wise distance matrix and cluster predictions
        >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
        >>> cluster_predictions = np.array(...)  # Replace with your data
        >>> # Calculate pointwise feature relevance using the "Next Best" method
        >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
        ...     feature_wise_distance_matrix, cluster_predictions
        ... )
        """
        fb_ac, fb_ba = self._best_calc(
            feature_wise_distance_matrix, cluster_predictions
        )
        # A zero/zero comparison has no feature-wise discrimination: score 0.
        denominator = fb_ba + fb_ac
        pointwise_scores = np.divide(
            fb_ba - fb_ac,
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator != 0,
        )
        return pd.DataFrame(pointwise_scores)


class XkmAllFlavour(BaseXkmFlavour):
    """
    This class calculates pointwise feature relevances for k-medoids clustering by comparing
    the distances to the actual assigned cluster with the complete distances over all clusters.

    Methods:
        - _calculate_pointwise_relevance(feature_wise_distance_matrix, cluster_predictions) -> pd.DataFrame:
            Calculate pointwise feature relevance using the distance to all clusters
            for each feature and observation.

    Example:

    >>> # Create an instance of XkmAllFlavour
    >>> xkm_flavour = XkmAllFlavour()
    >>> # Calculate pointwise feature relevance using the "All Features" method
    >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
    >>> cluster_predictions = np.array(...)  # Replace with your data
    >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
    ...     feature_wise_distance_matrix, cluster_predictions
    ... )
    """

    def _calculate_pointwise_relevance(
        self,
        feature_wise_distance_matrix: NDArray[
            Shape["* num_obs, * num_clusters, * num_features"], Floating  # type: ignore
        ],
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        cluster_counts: NDArray | None = None,
    ) -> pd.DataFrame:
        """
        Calculate pointwise feature relevances using the distance to all clusters
        for each feature and observation.

        Args:
            feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]):
                Feature-wise distance matrix of every feature to every cluster for each observation.
            cluster_predictions (NDArray[Shape["* num_obs"], Int]):
                Assigned clusters for each observation.

        Returns:
            pd.DataFrame: A DataFrame containing pointwise feature relevance scores.

        Example:

        >>> # Create an instance of XkmAllFlavour
        >>> xkm_flavour = XkmAllFlavour()
        >>> # Prepare feature-wise distance matrix and cluster predictions
        >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
        >>> cluster_predictions = np.array(...)  # Replace with your data
        >>> # Calculate pointwise feature relevance using the "All Features" method
        >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
        ...     feature_wise_distance_matrix, cluster_predictions
        ... )
        """
        complete_distances = np.sum(feature_wise_distance_matrix, axis=1)
        observation_indices = np.arange(feature_wise_distance_matrix.shape[0])
        actual_distances = feature_wise_distance_matrix[
            observation_indices, cluster_predictions, :
        ]
        n_clusters = feature_wise_distance_matrix.shape[1]
        # Policy: a feature with zero total distance receives -infinity.
        pointwise_scores = np.divide(
            complete_distances - n_clusters * actual_distances,
            complete_distances,
            out=np.full_like(complete_distances, -np.inf, dtype=float),
            where=complete_distances != 0,
        )
        return pd.DataFrame(pointwise_scores)


class XkmWithinScatterFlavour(BaseXkmFlavour):
    """
    This class calculates pointwise feature relevances for k-medoids clustering by cacluclating the contribution
    to the within scatter of the assigned cluster.

    Methods:
        - _calculate_pointwise_relevance(feature_wise_distance_matrix, cluster_predictions) -> pd.DataFrame:
            Calculate pointwise feature relevance using the distance to all clusters
            for each feature and observation.

    Example:

    >>> # Create an instance of XkmAllFlavour
    >>> xkm_flavour = XkmWithinScatterFlavour()
    >>> # Calculate pointwise feature relevance using the "All Features" method
    >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
    >>> cluster_predictions = np.array(...)  # Replace with your data
    >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
    ...     feature_wise_distance_matrix, cluster_predictions
    ... )
    """

    def _calculate_pointwise_relevance(
        self,
        feature_wise_distance_matrix: NDArray[
            Shape["* num_obs, * num_clusters, * num_features"], Floating  # type: ignore
        ],
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        cluster_counts: NDArray | None = None,
    ) -> pd.DataFrame:
        """
            Calculate pointwise feature relevances using the contribution to the within scatter of the
            assigned cluster.

            Args:
                feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]):
                    Feature-wise distance matrix of every feature to every cluster for each observation.
                cluster_predictions (NDArray[Shape["* num_obs"], Int]):
                    Assigned clusters for each observation.

            Returns:
                pd.DataFrame: A DataFrame containing pointwise feature relevance scores.

            Example:

            >>> # Create an instance of XkmAllFlavour
            >>> xkm_flavour = XkmAllFlavour()
            >>> # Prepare feature-wise distance matrix and cluster predictions
            >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
            >>> cluster_predictions = np.array(...)  # Replace with your data
            >>> # Calculate pointwise feature relevance using the "All Features" method
            >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
        ...     feature_wise_distance_matrix, cluster_predictions
        ... )
        """

        if feature_wise_distance_matrix.ndim == 3:
            observation_indices = np.arange(feature_wise_distance_matrix.shape[0])
            actual_distances = feature_wise_distance_matrix[
                observation_indices, cluster_predictions, :
            ]
        else:
            actual_distances = feature_wise_distance_matrix

        if cluster_counts is None:
            cluster_counts = np.bincount(cluster_predictions)
        pointwise_scores = actual_distances * cluster_counts[cluster_predictions, None]
        return pd.DataFrame(1 - pointwise_scores)


class XkmScatterRatioFlavour(BaseXkmFlavour):
    """
    This class calculates pointwise feature relevances for k-medoids clustering by comparing
    the contribution to the within scatter to the contribution to the between scatter.

    Methods:
        - _calculate_pointwise_relevance(feature_wise_distance_matrix, cluster_predictions) -> pd.DataFrame:
            Calculate pointwise feature relevance using the distance to all clusters
            for each feature and observation.

    Example:

    >>> # Create an instance of XkmAllFlavour
    >>> xkm_flavour = XkmAllFlavour()
    >>> # Calculate pointwise feature relevance using the "All Features" method
    >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
    >>> cluster_predictions = np.array(...)  # Replace with your data
    >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
    ...     feature_wise_distance_matrix, cluster_predictions
    ... )
    """

    def _calculate_pointwise_relevance(
        self,
        feature_wise_distance_matrix: NDArray[
            Shape["* num_obs, * num_clusters, * num_features"], Floating  # type: ignore
        ],
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        cluster_counts: NDArray | None = None,
    ) -> pd.DataFrame:
        """
        Calculate pointwise feature relevances using the distance to all clusters
        for each feature and observation.

        Args:
            feature_wise_distance_matrix (NDArray[Shape["* num_obs, * num_clusters, * num_features"], Floating]):
                Feature-wise distance matrix of every feature to every cluster for each observation.
            cluster_predictions (NDArray[Shape["* num_obs"], Int]):
                Assigned clusters for each observation.

        Returns:
            pd.DataFrame: A DataFrame containing pointwise feature relevance scores.

        Example:

        >>> # Create an instance of XkmAllFlavour
        >>> xkm_flavour = XkmAllFlavour()
        >>> # Prepare feature-wise distance matrix and cluster predictions
        >>> feature_wise_distance_matrix = np.array(...)  # Replace with your data
        >>> cluster_predictions = np.array(...)  # Replace with your data
        >>> # Calculate pointwise feature relevance using the "All Features" method
        >>> relevance_matrix = xkm_flavour._calculate_pointwise_relevance(
        ...     feature_wise_distance_matrix, cluster_predictions
        ... )
        """

        n_clusters = feature_wise_distance_matrix.shape[1]
        if cluster_counts is None:
            cluster_counts = np.bincount(cluster_predictions, minlength=n_clusters)
        n_obs_per_cluster = cluster_counts
        observation_indices = np.arange(feature_wise_distance_matrix.shape[0])
        actual_distances_scaled = (
            feature_wise_distance_matrix[observation_indices, cluster_predictions, :]
            * n_obs_per_cluster[cluster_predictions, None]
        )
        all_distances_scaled = np.sum(
            feature_wise_distance_matrix * n_obs_per_cluster[None, :, None], axis=1
        )
        other_distances_scaled = all_distances_scaled - actual_distances_scaled
        # Policy: every zero alternative-distance denominator scores -infinity,
        # including zero/zero. No epsilon changes nonzero denominators.
        pointwise_scores = np.divide(
            actual_distances_scaled,
            other_distances_scaled,
            out=np.full_like(actual_distances_scaled, np.inf, dtype=float),
            where=other_distances_scaled != 0,
        )
        return pd.DataFrame(1 - pointwise_scores)
