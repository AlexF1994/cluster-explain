import pandas as pd
from nptyping import NDArray, Shape
from nptyping.typing_ import Floating, Int
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from cxplain._validation import (
    validate_data,
    validate_feature_names,
    validate_predictions,
)
from cxplain.base_explainer import BaseExplainer, ExplainedClustering


class DecisionTreeExplainer(BaseExplainer):
    """
    A class for explaining clustering results using decision tree-based feature importance.

    Here a decision tree is fitted on a given clustering in order to extract feature importance values.
    Therefore the DecisionTreeClassifier from the scikit-learn package is used. You can configure the surrogate tree
    by handing over corresponding kwargs when initializing an instance of this explainer.


    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        tree (DecisionTreeClassifier): Decision tree classifier for feature importance computation.
        num_features (tuple): A tuple containing the number of features in the input data.

    Methods:
        - fit(self) -> DecisionTreeExplainer:
            Fits the decision tree classifier to the input data and cluster predictions,
            making the explainer ready for use.

        - explain(self) -> ExplainedClustering:
            Computes and returns global feature relevance scores based on the fitted decision tree.

    Example:

    >>> # Create a DecisionTreeExplainer instance
    >>> data = ...  # Input data for clustering
    >>> cluster_predictions = ...  # Cluster predictions for the input data
    >>> feature_names = ...  # Optional list of feature names
    >>> explainer = DecisionTreeExplainer(data, cluster_predictions, feature_names=feature_names)
    >>> # Fit the explainer
    >>> explainer.fit()
    >>> # Explain the clustering results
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
        self.tree = DecisionTreeClassifier(**kwargs)
        self.feature_names = validate_feature_names(feature_names, self.num_features)

    def fit(self):
        """
        Fits the decision tree classifier to the input data and cluster predictions, making the explainer ready for use.

        Returns:
            DecisionTreeExplainer: The fitted DecisionTreeExplainer instance.

        Example:

        >>> # Fit the explainer
        >>> explainer.fit()
        """
        if not self.is_fitted:
            self.tree.fit(self.data, self.cluster_predictions)
            self.is_fitted = True
        return self

    def _calculate_global_relevance(self) -> pd.DataFrame:
        """
        Calculates and returns global feature relevance scores based on the fitted decision tree.

        Returns:
            pd.DataFrame: A DataFrame containing global feature relevance scores.

        Notes:
            This method is intended for internal use and should not be called directly.
        """
        feature_importances = self.tree.tree_.compute_feature_importances(
            normalize=False
        )
        return pd.DataFrame(feature_importances).T.pipe(
            self._rename_feature_columns, self.num_features, self.feature_names
        )

    def explain(self) -> ExplainedClustering:
        """
        Computes and returns global feature relevance scores based on the fitted decision tree.

        Returns:
            ExplainedClustering: An instance of ExplainedClustering containing global feature relevance scores.

        Raises:
            NotFittedError: If the explainer is not fitted (fit method not called beforehand).

        Example:

        >>> # Explain the clustering results
        >>> explained_result = explainer.explain()
        """
        self._check_fitted()
        feature_importances = self._calculate_global_relevance()
        return ExplainedClustering(global_relevance=feature_importances.squeeze(axis=0))


class RandomForestExplainer(BaseExplainer):
    """
    A class for explaining clustering results using random forest-based feature importance.
    Here a random forest is fitted on a given clustering in order to extract feature importance values.
    Therefore the RandomForestClassifier from the scikit-learn package is used. You can configure the surrogate forest
    by handing over corresponding kwargs when initializing an instance of this explainer.


    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        forest (RandomForestClassifier): Random forest classifier for feature importance computation.
        num_features (int): The number of features in the input data.

    Methods:
        - fit(self) -> RandomForestExplainer:
            Fits the random forest classifier to the input data and cluster predictions,
            making the explainer ready for use.

        - explain(self) -> ExplainedClustering:
            Computes and returns global feature relevance scores based on the fitted random forest.

    Example:

    >>> # Create a RandomForestExplainer instance
    >>> data = ...  # Input data for clustering
    >>> cluster_predictions = ...  # Cluster predictions for the input data
    >>> feature_names = ...  # Optional list of feature names
    >>> explainer = RandomForestExplainer(data, cluster_predictions, feature_names=feature_names)
    >>> # Fit the explainer
    >>> explainer.fit()
    >>> # Explain the clustering results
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
        self.feature_names = validate_feature_names(feature_names, self.num_features)

    def fit(self):
        """
        Fits the random forest classifier to the input data and cluster predictions, making the explainer ready for use.

        Returns:
            RandomForestExplainer: The fitted RandomForestExplainer instance.

        Example:

        >>> # Fit the explainer
        >>> explainer.fit()
        """
        if not self.is_fitted:
            self.forest.fit(self.data, self.cluster_predictions)
            self.is_fitted = True
        return self

    def _calculate_global_relevance(self) -> pd.DataFrame:
        """
        Calculates and returns global feature relevance scores based on the fitted random forest.

        Returns:
            pd.DataFrame: A DataFrame containing global feature relevance scores.

        Notes:
            This method is intended for internal use and should not be called directly.
        """
        feature_importances = self.forest.feature_importances_
        return pd.DataFrame(feature_importances).T.pipe(
            self._rename_feature_columns, self.num_features, self.feature_names
        )

    def explain(self) -> ExplainedClustering:
        """
        Computes and returns global feature relevance scores based on the fitted random forest.

        Returns:
            ExplainedClustering: An instance of ExplainedClustering containing global feature relevance scores.

        Raises:
            NotFittedError: If the explainer is not fitted (fit method not called).

        Example:

        >>> # Explain the clustering results
        >>> explained_result = explainer.explain()
        """
        self._check_fitted()
        feature_importances = self._calculate_global_relevance()
        return ExplainedClustering(global_relevance=feature_importances.squeeze(axis=0))
