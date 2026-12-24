from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from statistics import mean
from typing import Literal

import numpy as np
import pandas as pd
from nptyping import Floating, Int, NDArray, Shape
from numpy.typing import NDArray as NumpyArray

from cxplain._validation import (
    validate_centers,
    validate_data,
    validate_feature_names,
    validate_predictions,
)
from cxplain.base_explainer import BaseExplainer, ExplainedClustering
from cxplain.errors import NotFittedError


def _is_finite_positive(value: float | NumpyArray[np.floating]) -> bool:
    """
    Return whether a scalar or every array element is finite and strictly positive.
    """
    return bool(np.isfinite(value).all() and (np.asarray(value) > 0).all())


@contextmanager
def _finite_arithmetic(quantity: str) -> Iterator[None]:
    """
    Translate invalid arithmetic to a contextual error without changing NumPy settings.

    Args:
        quantity (str): Calculation name used in the error message.

    Yields:
        None: The caller's calculation, with overflow, invalid and divide errors raised.

    Raises:
        ValueError: If the calculation raises FloatingPointError; the cause is preserved.
    """
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            yield
        except FloatingPointError as error:
            raise ValueError(
                f"{quantity} cannot be represented as finite float64 values."
            ) from error


class NeonExplainer(BaseExplainer, ABC):
    """
    A base class for explaining clustering results using the Neon (neuralization-propagation) method
    suggested in https://arxiv.org/abs/1906.07633. Subclasses are required to implement
    the abstract method _init_network for custom network initialization.

    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_centers (NDArray[Shape["* num_clusters, * num_features"], Floating]):
            Cluster centers for the input data.
        predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        num_clusters (int): The number of clusters.
        num_features (int): The number of features in the input data.
        networks (List[NeonNetwork]): List of NeonNetwork instances.

    Methods:
        - _init_network(self):
            Abstract method to initialize the neural network for explaining clustering results.
            Subclasses must implement this method.
    """

    def __init__(
        self,
        data: NDArray[Shape["* num_obs, * num_features"], Floating],  # type: ignore
        cluster_centers: NDArray[Shape["* num_clusters, * num_features"], Floating],  # type: ignore
        predictions: NDArray[Shape["* num_obs"], Int],  # type: ignore
        feature_names: list[str] | None = None,
        *,
        propagation: Literal["legacy", "new"] = "legacy",
    ) -> None:
        super().__init__()
        if propagation not in ("legacy", "new"):
            raise ValueError(
                f"Unknown propagation {propagation!r}; expected 'legacy' or 'new'."
            )
        self.propagation = propagation
        self.data = validate_data(data)
        self.num_features = self.data.shape[1]
        self.cluster_centers = validate_centers(
            cluster_centers, self.num_features, min_clusters=2
        )
        self.num_clusters = self.cluster_centers.shape[0]
        self.predictions = validate_predictions(
            predictions, self.data.shape[0], self.num_clusters
        )
        self.feature_names = validate_feature_names(feature_names, self.num_features)
        self.networks: list[KMeansNetwork] = []
        # constant across observations, so compute the squared center norms once
        with _finite_arithmetic("NEON center norms"):
            self._center_norms_sq = np.sum(self.cluster_centers**2, axis=1)
        self._hidden_layers: NumpyArray[np.floating] | None = None
        self._outputs: NumpyArray[np.floating] | None = None

    @abstractmethod
    def _init_network(self, index_observation: int) -> KMeansNetwork:
        pass


@dataclass
class KMeansNetwork:
    """
    A class representing a neuralized K-Means clustering, as described in https://arxiv.org/abs/1906.07633.

    Attributes:
        index_actual (int): The index of the actual cluster.
        weights (NDArray[Shape["* num_clusters, * num_features"], Floating]): Weights of the neural network.
        bias (NDArray[Shape["* num_clusters"], Floating]): Bias terms of the neural network.
        hidden_layer (Optional[NDArray[Shape["* num_clusters"], Floating]]): The hidden layer of the neural network.
        output (Optional[float]): The output of the neural network.
        propagation (Literal["legacy", "new"]): Keyword-only propagation rule;
            defaults to legacy for positional-constructor compatibility.
        midpoints (NDArray[np.floating] | None): Centroid midpoints, shape
            (n_clusters, n_features), required in new mode. They must come
            from the same centroids as weights and bias; those quantities alone
            do not uniquely identify the midpoints.

    Methods:
        - forward(self, observation) -> KMeansNetwork:
            Performs a forward pass of the neural network with the given observation and computes the output.

        - backward(self, observation, beta) -> NDArray[Shape["* num_features"], Floating]:
            Performs a backward pass of the neural network and computes feature
            relevance scores using LRP (Layer-wise Relevance Propagation).

        - _check_forward_pass(self):
            Checks if a forward pass has been conducted, raising an error if not.

    Example:

    >>> # Create a KMeansNetwork instance
    >>> index_actual = 0
    >>> weights = np.random.rand(3, 2)  # Weights for the neural network
    >>> bias = np.random.rand(3)  # Bias terms for the neural network
    >>> network = KMeansNetwork(index_actual, weights, bias)
    >>> # Perform a forward pass
    >>> observation = np.random.rand(2)  # Input observation
    >>> network.forward(observation)
    >>> # Perform a backward pass to compute feature relevances
    >>> beta = 0.5  # Beta value for the backward pass
    >>> feature_relevances = network.backward(observation, beta)
    >>> # Check if a forward pass has been conducted
    >>> network._check_forward_pass()
    """

    index_actual: int
    weights: NDArray[Shape["* num_clusters, * num_features"], Floating]  # type: ignore
    bias: NDArray[Shape["* num_clusters"], Floating]  # type: ignore
    hidden_layer: NumpyArray[np.floating] | None = None
    output: float | None = None
    propagation: Literal["legacy", "new"] = field(default="legacy", kw_only=True)
    midpoints: NumpyArray[np.floating] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """
        Validate propagation choice and the new mode's required geometry.
        """
        if self.propagation not in ("legacy", "new"):
            raise ValueError(
                f"Unknown propagation {self.propagation!r}; expected 'legacy' or 'new'."
            )
        if self.propagation == "new":
            if self.midpoints is None:
                raise ValueError("New propagation requires centroid midpoints.")
            self.midpoints = validate_data(self.midpoints, "midpoints")
            if self.midpoints.shape != self.weights.shape:
                raise ValueError(
                    "midpoints must have the same shape as weights (k, n_features)."
                )

    def forward(
        self,
        observation: NDArray[Shape["* num_features"], Floating],  # type: ignore
    ) -> KMeansNetwork:
        """
        Performs a forward pass of the neuralized K-Means network with the given observation and computes the output.

        Args:
            observation (NDArray[Shape["* num_features"], Floating]): Input observation for the forward pass.

        Returns:
            KMeansNetwork: The KMeansNetwork instance after the forward pass.

        Example:

        >>> # Perform a forward pass
        >>> observation = np.random.rand(2)  # Input observation
        >>> network.forward(observation)
        """
        if self.weights.shape[0] < 2:
            raise ValueError("NEON requires at least 2 cluster centers.")
        with _finite_arithmetic("NEON margins"):
            hidden = self.weights.dot(observation) + self.bias
        output = float(
            self._decision_outputs(hidden[None, :], np.array([self.index_actual]))[0]
        )
        self.hidden_layer = hidden
        self.output = output
        return self

    @staticmethod
    def _decision_outputs(
        hidden: NumpyArray[np.floating],
        assigned_clusters: NumpyArray[np.integer],
    ) -> NumpyArray[np.floating]:
        """
        Select each observation's nearest competing margin and validate it.

        Args:
            hidden (NDArray[np.floating]): Computed margins, shape (n_obs, k).
            assigned_clusters (NDArray[np.integer]): Assigned indices, shape (n_obs,).

        Returns:
            NDArray[np.floating]: Positive decision margins, shape (n_obs,).

        Raises:
            ValueError: If margins are nonfinite or an assignment is tied or incorrect.
        """
        if not np.isfinite(hidden).all():
            raise ValueError(
                "NEON margins cannot be represented as finite float64 values."
            )
        alternatives = np.arange(hidden.shape[1])[None, :] != assigned_clusters[:, None]
        outputs = hidden.min(axis=1, where=alternatives, initial=np.inf)
        if not _is_finite_positive(outputs):
            raise ValueError(
                "NEON requires finite positive margins: ties and non-nearest assignments are undefined."
            )
        return outputs

    def backward(
        self,
        observation: NDArray[Shape["* num_features"], Floating],
        beta: float,  # type: ignore
    ) -> NDArray[Shape["* num_features"], Floating]:  # type: ignore
        """
        Performs a backward pass of the neuralized K-Means network and computes feature relevance scores for one
        observation using LRP (Layer-wise Relevance Propagation).

        New mode uses Eq. (4) and the stored centroid midpoints. Legacy mode
        retains competitor-normalized propagation. Both use the caller's beta;
        for batch parity estimate it over the whole dataset using Eq. (3).

        Args:
            observation (NDArray[Shape["* num_features"], Floating]): Input observation for the backward pass.
            beta: Beta value for the backward pass.

        Returns:
            NDArray[Shape["* num_features"], Floating]: Feature relevance scores computed during the backward pass.

        Example:

        >>> # Perform a backward pass to compute feature relevances
        >>> beta = 0.5  # Beta value for the backward pass
        >>> feature_relevances = network.backward(observation, beta)
        """
        self._check_forward_pass()

        return self._propagate(
            np.asarray(observation)[None, :],
            np.asarray(self.hidden_layer)[None, :],
            np.asarray([self.output]),
            beta,
        )[0]

    def _propagate(
        self,
        observations: NumpyArray[np.floating],
        hidden: NumpyArray[np.floating],
        outputs: NumpyArray[np.floating],
        beta: float,
    ) -> NumpyArray[np.floating]:
        """
        Propagate a same-cluster batch through the selected input rule.

        Args:
            observations (NDArray[np.floating]): Inputs, shape (n_obs, n_features).
            hidden (NDArray[np.floating]): Margins, shape (n_obs, n_clusters).
            outputs (NDArray[np.floating]): Positive decision margins, shape (n_obs,).
            beta (float): Finite nonnegative stiffness, shared across the dataset.

        Returns:
            NDArray[np.floating]: Signed relevance, shape (n_obs, n_features).

        Raises:
            ValueError: If stiffness, margins, or numerical results are invalid.
        """
        if not np.isfinite(beta) or beta < 0:
            raise ValueError(f"beta must be finite and nonnegative; received {beta}.")
        if not np.isfinite(hidden).all() or not _is_finite_positive(outputs):
            raise ValueError(
                "NEON requires finite positive margins: ties and non-nearest assignments are undefined."
            )
        alternatives = np.flatnonzero(
            np.arange(self.weights.shape[0]) != self.index_actual
        )
        margins = hidden[:, alternatives]
        propagators: dict[str, Callable[..., NumpyArray[np.floating]]] = {
            "legacy": self._legacy_relevance,
            "new": self._new_relevance,
        }
        with _finite_arithmetic(f"{self.propagation.capitalize()} NEON relevance"):
            # Eq. (2): a shifted softmax preserves the probabilities. Only
            # negligible competitor weights may underflow or have infinite gaps.
            with np.errstate(over="ignore", under="ignore"):
                probabilities = np.exp(
                    -(margins - margins.min(axis=1, keepdims=True)) * beta
                )
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            relevance = propagators[self.propagation](
                observations, margins, outputs, probabilities, alternatives
            )
        if not np.isfinite(relevance).all():
            raise ValueError(
                f"{self.propagation.capitalize()} NEON relevance cannot be represented as finite float64 values."
            )
        return relevance

    def _legacy_relevance(
        self,
        observations: NumpyArray[np.floating],
        margins: NumpyArray[np.floating],
        outputs: NumpyArray[np.floating],
        probabilities: NumpyArray[np.floating],
        alternatives: NumpyArray[np.intp],
    ) -> NumpyArray[np.floating]:
        """
        Normalize competing contributions per feature using the legacy formula.

        Inputs have shapes (n_obs, n_features), (n_obs, k-1), (n_obs,),
        (n_obs, k-1), and (k-1,). Common positive scales cancel in each
        feature's ratio; denominator signs and zero-denominator errors remain.
        This differs from Eq. (4) at https://arxiv.org/abs/1906.07633.
        """
        scaled_hidden = margins / margins.max(axis=1, keepdims=True)
        competitor_weights = self.weights[alternatives] / 4
        offset_scale = np.maximum(
            np.abs(observations), np.abs(competitor_weights).max(axis=0)
        )
        if np.any(offset_scale == 0):
            raise ValueError(
                "Legacy NEON contribution denominator is zero for a constant coordinate."
            )
        scaled_observations = observations / offset_scale
        denominator = np.zeros_like(observations)
        numerator = np.zeros_like(observations)
        # Accumulate competitors without allocating an (n_obs, k, n_features) tensor.
        for k, weight in enumerate(competitor_weights):
            contribution = (
                scaled_observations - weight / offset_scale
            ) * scaled_hidden[:, k, None]
            denominator += contribution
            numerator += probabilities[:, k, None] * contribution
        if np.any(denominator == 0):
            raise ValueError(
                "Legacy NEON contribution denominator is zero; relevance is undefined."
            )
        return (numerator / denominator) * outputs[:, None]

    def _new_relevance(
        self,
        observations: NumpyArray[np.floating],
        margins: NumpyArray[np.floating],
        outputs: NumpyArray[np.floating],
        probabilities: NumpyArray[np.floating],
        alternatives: NumpyArray[np.intp],
    ) -> NumpyArray[np.floating]:
        """
        Redistribute each competitor's relevance across features using Eq. (4).

        Inputs have shapes (n_obs, n_features), (n_obs, k-1), (n_obs,),
        (n_obs, k-1), and (k-1,). True midpoint contributions use neuron weights
        and per-competitor margins, not legacy's per-feature denominators.
        See https://arxiv.org/html/1906.07633v2, Eqs. (2) and (4).
        """
        if self.midpoints is None:
            raise ValueError("New propagation requires centroid midpoints.")
        relevance = np.zeros_like(observations)
        for position, k in enumerate(alternatives):
            # sum_i (x_i-m_ki) w_ki = h_k. Since outputs/h_k <= 1,
            # dividing first avoids an unnecessary overflowing intermediate.
            factor = probabilities[:, position] * (outputs / margins[:, position])
            relevance += (observations - self.midpoints[k]) * (
                self.weights[k] * factor[:, None]
            )
        return relevance

    def _check_forward_pass(self):
        """
        Checks if a forward pass has been conducted, raising an error if not.

        Raises:
            NotFittedError: Raised if no forward pass has been conducted beforehand.

        Notes:
            This method is intended for internal use and should not be called directly.

        Example:

        >>> # Check if a forward pass has been conducted
        >>> network._check_forward_pass()
        """
        if self.hidden_layer is None or self.output is None:
            raise NotFittedError("You have to conduct a forward pass first!")


class NeonKMeansExplainer(
    NeonExplainer
):  # TODO: Maybe use factory method for different Neon Exlpainers
    """
    This class uses the Neon (neuralization-propagation) method, suggested
    in https://arxiv.org/abs/1906.07633, to explain K-Means clustering results by computing pointwise,
    cluster, and global feature relevance scores.

    Notes:
        Set propagation="new" to apply Eqs. (2)–(4) with true centroid
        midpoints and feature-normalized contributions per competitor. This
        conserves the decision margin and is translation-invariant mathematically,
        subject to floating-point accuracy. The default propagation="legacy"
        retains competitor-normalized input propagation for compatibility;
        legacy scores do not generally conserve evidence or translation invariance.

        At least two centers and strictly nearest-center assignments are required.
        Ties, duplicate assigned centers, and unrepresentable calculations raise
        ValueError. Zero per-feature denominators are rejected in legacy mode;
        nondiscriminative features correctly receive zero in new mode.

    Attributes:
        data (NDArray[Shape["* num_obs, * num_features"], Floating]): Input data for clustering.
        cluster_centers (NDArray[Shape["* num_clusters, * num_features"], Floating]): Cluster centers
                                                                                      for the input data.
        predictions (NDArray[Shape["* num_obs"], Int]): Cluster predictions for the input data.
        feature_names (Optional[List[str]]): Optional list of feature names.
        num_clusters (int): The number of clusters.
        num_features (int): The number of features in the input data.
        networks (List[KMeansNetwork]): List of KMeansNetwork instances for explaining clustering results.
        propagation (Literal["legacy", "new"]): Input propagation rule; defaults to legacy.

    Methods:
        - _init_network(self, index_observation) -> KMeansNetwork:
            Initializes and returns a KMeansNetwork for a specific observation.

        - _calculate_pointwise_relevance(self) -> pd.DataFrame:
            Computes pointwise feature relevance scores for the input data.

        - _calculate_cluster_relevance(self, pointwise_scores) -> pd.DataFrame:
            Computes cluster-wise feature relevance scores based on pointwise scores.

        - _calculate_global_relevance(self, pointwise_scores) -> pd.Series:
            Computes global feature relevance scores based on pointwise scores.

        - _get_beta(self) -> float:
            Computes the beta value for relevance calculations.

        - fit(self):
            Fits the explainer by initializing KMeansNetwork instances for each observation.

        - explain(self) -> ExplainedClustering:
            Explains clustering results by computing pointwise, cluster, and global feature relevance scores.

    Example:

    >>> explainer = NeonKMeansExplainer(
    ...     np.array([[0., 0.]]), np.array([[0., 0.], [2., 1.]]),
    ...     np.array([0]), propagation="new",
    ... )
    >>> explainer.fit_explain().pointwise_relevance_df.to_numpy()
    array([[4., 1.]])
    """

    def _init_network(self, index_observation: int) -> KMeansNetwork:
        """
        Initializes and returns a KMeansNetwork for a specific observation.

        Args:
            index_observation: Index of the observation for which to initialize the network.

        Returns:
            KMeansNetwork: Initialized KMeansNetwork instance.

        Example:

        >>> # Initialize a KMeansNetwork for a specific observation
        >>> network = explainer._init_network(index_observation)
        """
        index_actual = self.predictions[index_observation]
        center_actual = self.cluster_centers[index_actual]
        weights = 2 * (center_actual - self.cluster_centers)
        bias = self._center_norms_sq - self._center_norms_sq[index_actual]

        midpoints = (
            center_actual / 2 + self.cluster_centers / 2
            if self.propagation == "new"
            else None
        )
        return KMeansNetwork(
            index_actual=index_actual,
            weights=weights,
            bias=bias,
            propagation=self.propagation,
            midpoints=midpoints,
        )

    def _calculate_pointwise_relevance(self) -> pd.DataFrame:
        """
        Computes pointwise feature relevance scores for the input data.

        Returns:
            pd.DataFrame: Pointwise feature relevance scores.

        Example:

        >>> # Compute pointwise feature relevance scores
        >>> pointwise_relevance = explainer._calculate_pointwise_relevance()
        """
        self._check_fitted()  # TODO: fitted decorator
        if self._hidden_layers is None or self._outputs is None:
            raise NotFittedError("Call fit() to calculate NEON margins first.")
        beta = self._get_beta()
        relevances = np.empty_like(self.data)
        for prediction in np.unique(self.predictions):
            rows = np.flatnonzero(self.predictions == prediction)
            network = self.networks[rows[0]]
            relevances[rows] = network._propagate(
                self.data[rows],
                self._hidden_layers[rows],
                self._outputs[rows],
                beta,
            )

        return pd.DataFrame(relevances).pipe(
            self._rename_feature_columns, self.num_features, self.feature_names
        )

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
            pointwise_scores, self.predictions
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
        self._check_fitted()
        return self._aggregate_relevance(
            pointwise_scores, self.predictions
        ).global_relevance

    def _get_beta(self) -> float:
        """
        Computes the beta value for relevance calculations as 1 divided by the average of the
        outputs of the neuralized K-Means network, as described in https://arxiv.org/abs/1906.07633.

        Returns:
            float: The beta value.

        Example:

        >>> # Compute the beta value
        >>> beta = explainer._get_beta()
        """
        self._check_fitted()
        if self._outputs is None:
            raise NotFittedError("Call fit() to calculate NEON margins first.")
        average_output = float(mean(self._outputs))
        if not _is_finite_positive(average_output):
            raise ValueError(
                "NEON beta requires a finite positive average decision margin."
            )
        beta = 1.0 / average_output
        if not np.isfinite(beta):
            raise ValueError(
                "NEON beta cannot be represented as a finite float64 value."
            )
        return beta

    def fit(self):
        """
        Fits the explainer by initializing KMeansNetwork instances for each observation.

        Example:

        >>> # Fit the explainer
        >>> explainer.fit()
        """
        if not self.is_fitted:
            actual_centers = self.cluster_centers[self.predictions]
            actual_norms_sq = self._center_norms_sq[self.predictions]
            with _finite_arithmetic("NEON margins"):
                hidden = (
                    2
                    * (
                        np.sum(actual_centers * self.data, axis=1, keepdims=True)
                        - self.data @ self.cluster_centers.T
                    )
                    + self._center_norms_sq
                    - actual_norms_sq[:, None]
                )
            outputs = KMeansNetwork._decision_outputs(hidden, self.predictions)
            self._hidden_layers = hidden
            self._outputs = outputs

            weights_by_cluster = 2 * (
                self.cluster_centers[:, None, :] - self.cluster_centers[None, :, :]
            )
            biases_by_cluster = (
                self._center_norms_sq[None, :] - self._center_norms_sq[:, None]
            )
            midpoints_by_cluster = (
                {
                    int(prediction): self.cluster_centers[prediction] / 2
                    + self.cluster_centers / 2
                    for prediction in np.unique(self.predictions)
                }
                if self.propagation == "new"
                else {}
            )
            self.networks = [
                KMeansNetwork(
                    index_actual=prediction,
                    weights=weights_by_cluster[prediction],
                    bias=biases_by_cluster[prediction],
                    hidden_layer=self._hidden_layers[index],
                    output=self._outputs[index],
                    propagation=self.propagation,
                    midpoints=midpoints_by_cluster.get(int(prediction)),
                )
                for index, prediction in enumerate(self.predictions)
            ]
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
