from __future__ import annotations

import numpy as np
import pandas as pd
from nptyping import NDArray, Shape
from nptyping.typing_ import Floating, Int
from shap import TreeExplainer
from sklearn.ensemble import RandomForestClassifier

from cxplain._validation import (
    validate_data,
    validate_feature_names,
    validate_predictions,
)
from cxplain.base_explainer import BaseExplainer, ExplainedClustering


class ShapExplainer(BaseExplainer):
    """
    Explain clustering using SHAP (SHapley Additive exPlanations) values,
    currently supporting Random Forest as the base classifier as well as the TreeExplainer for explanations.
    You can configure the base classifier by handing over corresponding kwargs
    when initializing an instance of this explainer.

    Notes:
        Labels are matched to ``forest.classes_``, not used as output-axis indices.
        Negative/non-contiguous integer labels and string labels are supported.
        Original labels are preserved in cluster-level results.

        Accepts TreeExplainer's class-last arrays (SHAP >= 0.45) and older
        per-class lists. Single-class 2D values gain an explicit output axis;
        a constant single-class forest has zero feature attribution. Other
        layouts raise ValueError rather than guessing an axis order. Layouts
        follow https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html.

    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        num_features (int): The number of features in the input data.
        forest (RandomForestClassifier): Random Forest classifier used for SHAP value calculation.
        explainer (TreeExplainer): The SHAP explainer instance.

    Methods:
        - fit(self):
            Fits the explainer by training the Random Forest classifier and initializing the SHAP explainer.

        - _calculate_pointwise_relevance(self) -> pd.DataFrame:
            Computes pointwise feature relevance scores using SHAP values.

        - _get_relevant_shap_values(shap_values, class_indices)
            -> NDArray[Shape["* num_obs, * num_features"], Floating]:
            Extracts only the SHAP values of to the assigned cluster for each observation.

        - _calculate_cluster_relevance(self, pointwise_scores) -> pd.DataFrame:
            Computes cluster-wise feature relevance scores based on pointwise scores.

        - _calculate_global_relevance(self, pointwise_scores) -> pd.Series:
            Computes global feature relevance scores based on pointwise scores.

        - explain(self) -> ExplainedClustering:
            Explains clustering results by computing pointwise, cluster, and global feature relevance scores.

    Example:

    >>> # Create a ShapExplainer instance
    >>> data = ...  # Input data for clustering
    >>> cluster_predictions = ...  # Cluster predictions for the input data
    >>> feature_names = ...  # Optional list of feature names
    >>> explainer = ShapExplainer(data, cluster_predictions, feature_names=feature_names)
    >>> # Fit the explainer
    >>> explainer.fit()
    >>> # Explain clustering results
    >>> explained_result = explainer.explain()
    """

    def __init__(
        self,
        data: NDArray[Shape["* num_obs, * num_features"], Floating],  # type: ignore
        cluster_predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        feature_names: list[str] | None = None,
        **kwargs,
    ):
        super().__init__()
        self.data = validate_data(data)
        self.num_features = self.data.shape[1]
        self.cluster_predictions = validate_predictions(
            cluster_predictions, self.data.shape[0]
        )
        self.forest = RandomForestClassifier(**kwargs)
        self.explainer = None
        self.feature_names = validate_feature_names(feature_names, self.num_features)

    def fit(self):
        """
        Fits the explainer by training the Random Forest classifier and initializing the SHAP explainer.

        Example:

        >>> # Fit the explainer
        >>> explainer.fit()
        """
        if not self.is_fitted:
            self.forest.fit(self.data, self.cluster_predictions)
            self.explainer = TreeExplainer(self.forest)  # type: ignore
            self.is_fitted = True
        return self

    def _calculate_pointwise_relevance(self) -> pd.DataFrame:
        """
        Computes pointwise feature relevance scores using SHAP values.

        Returns:
            pd.DataFrame: Pointwise feature relevance scores based on SHAP values.

        Example:

        >>> # Compute pointwise feature relevance scores
        >>> pointwise_relevance = explainer._calculate_pointwise_relevance()
        """
        self._check_fitted()
        raw_values = self.explainer.shap_values(self.data)
        shap_values = (
            np.stack(raw_values, axis=-1)
            if isinstance(raw_values, list)
            else np.asarray(raw_values)
        )
        num_classes = len(self.forest.classes_)
        if num_classes == 1 and shap_values.ndim == 2:
            shap_values = shap_values[:, :, None]
        expected_shape = (*self.data.shape, num_classes)
        if shap_values.shape != expected_shape:
            raise ValueError(
                f"Unsupported SHAP output shape {shap_values.shape}; expected "
                f"{expected_shape} with classes on the last axis."
            )
        class_indices = pd.Index(self.forest.classes_).get_indexer(
            self.cluster_predictions
        )
        if np.any(class_indices < 0):
            raise ValueError(
                "Cluster predictions contain labels absent from the fitted forest's classes_."
            )
        relevant_shap_values = self._get_relevant_shap_values(
            shap_values, class_indices
        )
        return pd.DataFrame(relevant_shap_values).pipe(
            self._rename_feature_columns, self.num_features, self.feature_names
        )

    @staticmethod
    def _get_relevant_shap_values(
        shap_values: NDArray[
            Shape["* num_obs, * num_features, * num_cluster"], Floating  # type: ignore
        ],
        class_indices: NDArray[Shape["* num_obs"], Int],  # type: ignore
    ):
        """
        Extract the assigned class's SHAP values using encoded output positions.

        Args:
            shap_values (NDArray): SHAP values, shape (n_obs, n_features, n_classes).
            class_indices (NDArray): Integer positions in forest.classes_, shape
                (n_obs,). These are not the original cluster labels.

        Returns:
            NDArray[Shape["* num_obs, * num_features"], Floating]: Relevant SHAP values.

        Example:

        >>> # Extract relevant SHAP values
        >>> relevant_shap_values = explainer._get_relevant_shap_values(shap_values, class_indices)
        """
        observation_indices = np.arange(shap_values.shape[0])
        return shap_values[observation_indices, :, class_indices]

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
        self._check_fitted()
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
