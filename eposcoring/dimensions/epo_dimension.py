import numpy as np
import torch
import collections
from typing import NamedTuple, List, Optional
from sklearn.base import BaseEstimator, ClassifierMixin
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.semantic_dimension import SemanticDimension


class _LDAProjectionWrapper(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible adapter for DecisionBoundaryDisplay.

    DecisionBoundaryDisplay creates a 2-D meshgrid in LD1/LD2 space and
    calls estimator.predict(grid_points) where grid_points.shape = (n, 2).
    The original lda.predict expects n_pca_components-dimensional input, so
    it cannot be passed directly.

    This wrapper bridges that input-dimension mismatch: it receives 2-D LD
    coordinates, back-projects them into PCA space via the normalised
    discriminant vectors, and delegates to the original estimator.  No
    second LDA fit is required or performed.

    The decision boundaries are identical to those of the original LDA
    because LDA decisions depend only on the discriminant projections;
    components of the input orthogonal to the LD subspace cancel in the
    argmax and carry no class information.

    Attributes exposed for DecisionBoundaryDisplay and plot_ellipse:
        classes_      — from the original LDA
        means_        — class means projected to 2-D LD space
        covariance_   — pooled within-class covariance in 2-D LD space
    """

    def __init__(self, lda, ld_vecs: np.ndarray, proj: np.ndarray, y: np.ndarray):
        """
        Args:
            lda:      LinearDiscriminantAnalysis fitted in PCA space.
            ld_vecs:  (2, n_pca) normalised discriminant direction matrix.
            proj:     (n, 2) training projections  (X_pca @ ld_vecs.T).
            y:        (n,) integer class labels used to fit lda.
        """
        self.classes_    = lda.classes_
        self.means_      = lda.means_ @ ld_vecs.T          # (n_classes, 2)
        self.covariance_ = self._pooled_cov(proj, y)       # (2, 2)
        self._lda        = lda
        self._ld_vecs    = ld_vecs

    @staticmethod
    def _pooled_cov(proj: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Pooled within-class covariance in 2-D LD space."""
        classes = np.unique(y)
        cov = np.zeros((2, 2))
        for c in classes:
            X_c = proj[y == c]
            if len(X_c) > 1:
                cov += (len(X_c) - 1) * np.cov(X_c.T)
        return cov / (len(y) - len(classes))

    def fit(self, X, y):           # satisfy sklearn interface; already fitted
        return self

    def predict(self, X2d: np.ndarray) -> np.ndarray:
        """Predict by back-projecting 2-D LD coords into PCA space."""
        return self._lda.predict(X2d @ self._ld_vecs)

    def predict_proba(self, X2d: np.ndarray) -> np.ndarray:
        return self._lda.predict_proba(X2d @ self._ld_vecs)

class EPODimension(SemanticDimension):
    '''Computes an EPODimension from two sets of statements that form an 
    antonymical relationship (ie. semantic differentials).
    The EPODimension's transformation vector will be orthogonal to the subspace 
    spanned by the set of SemanticDimensions specified by make_orthogonal_to'''
    
    def __init__(
        self,
        sent_pos: str,
        sent_neg: str,
        dimension_name: str,
        language_model: TransformersModel,
        tokens_pos: List[tuple[str,int,int]] = [],
        tokens_neg: List[tuple[str,int,int]] = [],
        layers: Optional[List[int]] = [-1],
        concatenate_blocks: Optional[bool] = True,
        ortho_method: str = "averaging",
        make_orthogonal_to: Optional[List[SemanticDimension]] = None,
        polar_cats: Optional[List[str]] = None,
        polar_pairs: Optional[List[List[tuple]]] = None,
    ):

        super().__init__(
            sent_pos,
            sent_neg,
            tokens_pos,
            tokens_neg,
            dimension_name,
            language_model,
            layers,
            concatenate_blocks,
        )

        self.ortho_method = ortho_method
        self.make_orthogonal_to = make_orthogonal_to if ortho_method == "averaging" else None
        self.polar_cats = polar_cats
        self.polar_pairs = polar_pairs


    def __call__(self):
        """Computes the epo transformation vector.

        Args:
            None, only uses attributes.
        """

        if self.ortho_method == "pca" and self.make_orthogonal_to is None:
            print("PCA orthogonalization method selected. The resulting dimension will be orthogonal to the subspace spanned by the specified dimensions.")
            epo_vec_list = self.get_dimension_vectors()
            print(f"length of epo_vec_list: {len(epo_vec_list)}")
            # if multiple vectors are produced we reduce them to a single
            # representative. Use the specified ortho_method to combine them.
            if len(epo_vec_list) > 1:
                epo_vector = self.compute_first_principal_component(
                    epo_vec_list
                )

            else:
                epo_vector = epo_vec_list[0]

            print(epo_vector.shape)
            
        elif self.ortho_method == "averaging" and self.make_orthogonal_to is not None:    
                    
            self.positive_pole = self.get_pole_embedding(
                self.sent_pos,
                self.tokens_pos,
            )

            self.negative_pole = self.get_pole_embedding(
                self.sent_neg,
                self.tokens_neg,
            )

            epo_vector = self.compute_dimension_vector()
            
            for i, dim in enumerate(self.make_orthogonal_to):
                u = np.asarray(dim.semantic_dimension.dimension_vector).reshape(-1)
                dot = np.dot(epo_vector, u)
                print(f"dot with basis vector {i}: {dot}")

            epo_vector = self.orthogonalize(epo_vector)
            print("after orthogonalization:\n")
            for i, dim in enumerate(self.make_orthogonal_to):
                u = np.asarray(dim.semantic_dimension.dimension_vector).reshape(-1)
                dot = np.dot(epo_vector, u)
                print(f"dot with basis vector {i}: {dot}")

            # epo_vector = np.transpose(epo_vector_T)
            self.get_max_min(epo_vector)

        epo_vector = torch.tensor(epo_vector, dtype=torch.float32)

        semantic_dimension_transform = collections.namedtuple(
            "semantic_dimension", ["dimension",
                                   "dimension_vector",
                                   "max_value",
                                   "min_value"
                                   ])
        
        self.semantic_dimension = semantic_dimension_transform(
            self.dimension_name,
            epo_vector,
            self.pos_score,
            self.neg_score
            )


    def get_dimension_vectors(
        self
    ):

        """Returns a list of semantic differentials
        for the given list of positive and negative embeddings. 
        """

        self.language_model.model.to(self.device)

        dim_embed_list = []

        for pos_tuple, neg_tuple in zip(self.tokens_pos, self.tokens_neg):
            pos_pole_encoded = self.language_model.tokenizer(pos_tuple[0], return_tensors="pt",
                                                    padding=True).to(self.device)
            neg_pole_encoded = self.language_model.tokenizer(neg_tuple[0], return_tensors="pt",
                                                    padding=True).to(self.device)
            
            pos_pole_embed = self.get_embedding(pos_pole_encoded)
            neg_pole_embed = self.get_embedding(neg_pole_encoded)

            print(pos_pole_embed.shape)
            print(pos_pole_embed.shape)

            dim_embed = self.compute_dimension_vector(pos_pole_embed, neg_pole_embed)

            dim_embed_list.append(dim_embed)

        return dim_embed_list    

    def analyze_polar_pairs_pca(self, n_components: int = 10, center: bool = True) -> dict:
        """Runs pooled PCA on all polar_pairs differential vectors and returns
        individual pole projections onto each PC.

        PCA axes are estimated from the differential vectors embed(pos)-embed(neg)
        so they capture directions of maximum semantic contrast. Each pole is then
        projected individually onto those axes.

        Sign convention: PC_j is flipped when needed so that the mean projection
        of positive poles is greater than the mean projection of negative poles,
        i.e. positive poles score positive and negative poles score negative.

        Args:
            n_components: Number of PCs to retain in the output.
            center: Whether to mean-centre the differential matrix before SVD
                    (standard PCA).

        Returns:
            dict with keys:
                "loadings"           DataFrame of individual pole projections,
                                     3-level MultiIndex (category, sentence, pole)
                                     where pole is "pos" or "neg"
                "category_means"     DataFrame (category x PCs) with 2-level
                                     column MultiIndex (PC, "pos"/"neg"), showing
                                     mean projection per category and pole
                "explained_variance" Series of fraction of total variance per PC
        """
        import pandas as pd

        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling analyze_polar_pairs_pca.")

        self.language_model.model.to(self.device)

        pos_embeds = []
        neg_embeds = []
        row_data = []    # (category, pos_sentence_label, neg_sentence_label)
        category_list = []

        for cat, pairs in zip(self.polar_cats, self.polar_pairs):
            for pos_tuple, neg_tuple in pairs:
                pos_embed = self.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten()
                neg_embed = self.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten()
                pos_embeds.append(pos_embed)
                neg_embeds.append(neg_embed)
                row_data.append((cat, pos_tuple[0][:60].rstrip(), neg_tuple[0][:60].rstrip()))
                category_list.append(cat)

        P = np.array(pos_embeds)   # (n_pairs, emb_dim)
        N = np.array(neg_embeds)   # (n_pairs, emb_dim)
        X = P - N                  # differential matrix for PCA

        if center:
            X = X - X.mean(axis=0)

        U, S, Vt = np.linalg.svd(X, full_matrices=False)

        n_components = min(n_components, len(S))
        components = Vt[:n_components]          # (n_components, emb_dim)

        pos_loadings = P @ components.T         # (n_pairs, n_components)
        neg_loadings = N @ components.T         # (n_pairs, n_components)

        # Flip PC_j if positive poles don't project higher than negative poles on average
        signs = np.where(
            pos_loadings.mean(axis=0) >= neg_loadings.mean(axis=0), 1.0, -1.0
        )
        pos_loadings = pos_loadings * signs
        neg_loadings = neg_loadings * signs

        explained_var = S[:n_components] ** 2 / np.sum(S ** 2)
        col_names = [f"PC{i+1} ({ev:.1%})" for i, ev in enumerate(explained_var)]

        # --- per-pole loadings DataFrame: interleaved pos/neg rows per pair ---
        rows = []
        mi_tuples = []
        for i, (cat, pos_label, neg_label) in enumerate(row_data):
            rows.append(pos_loadings[i])
            mi_tuples.append((cat, pos_label, "pos"))
            rows.append(neg_loadings[i])
            mi_tuples.append((cat, neg_label, "neg"))

        mi = pd.MultiIndex.from_tuples(mi_tuples, names=["category", "sentence", "pole"])
        df_loadings = pd.DataFrame(rows, index=mi, columns=col_names)

        # --- per-category mean loadings split by pole ---
        category_arr = np.array(category_list)
        mean_data = {}
        for cat in self.polar_cats:
            mask = category_arr == cat
            mean_data[(cat, "pos")] = pos_loadings[mask].mean(axis=0)
            mean_data[(cat, "neg")] = neg_loadings[mask].mean(axis=0)

        df_means = pd.DataFrame(mean_data, index=col_names).T
        df_means.index = pd.MultiIndex.from_tuples(df_means.index, names=["category", "pole"])

        # --- explained variance Series ---
        ev_series = pd.Series(explained_var, index=col_names, name="explained_variance")

        # Store components for potential downstream use
        self.pca_components_ = components * signs[:, np.newaxis]
        self.pca_explained_variance_ = explained_var

        return {
            "loadings": df_loadings,
            "category_means": df_means,
            "explained_variance": ev_series,
        }

    def analyze_polar_pairs_pca_lda(
        self,
        target_cat: str,
        n_pca_components: int = 10,
        center: bool = True,
    ) -> dict:
        """PCA → LDA pipeline for discriminating a target polar_cat from the rest.

        Steps:
            1. Embed all poles from all polar_cats.
            2. Run pooled PCA on the differential vectors (P - N) to obtain
               n_pca_components axes capturing maximum semantic contrast.
            3. Project every individual pole (pos and neg separately) into
               PCA space.
            4. Fit a 3-class equal-covariance LDA on those projections:
                   class 0 → negative poles of target_cat
                   class 1 → positive poles of target_cat
                   class 2 → all poles of the remaining categories (nuisance)
            5. Return the K-1 = 2 discriminant axes (LD1, LD2) together with
               projections for all poles.

        Typical axis interpretation:
            LD1 separates {target poles} vs {nuisance}
            LD2 separates {pos target} vs {neg target}

        Sign convention for both LDs: positive-target poles project higher
        than negative-target poles (mirrors the PCA sign convention).

        To force nuisance scores to zero on your final scoring axis, subtract
        class_means.loc["nuisance"] from the projections on that axis.

        Args:
            target_cat: Name of the polar_cat to treat as the target class.
                        Must be present in self.polar_cats.
            n_pca_components: Number of PCA components fed into LDA. Default 10.
            center: Whether to mean-centre the differential matrix before PCA.
                    Regularisation is handled automatically via Ledoit-Wolf
                    shrinkage inside sklearn's LDA (solver='lsqr',
                    shrinkage='auto').

        Returns:
            dict with keys:
                "projections"            DataFrame of LD1/LD2 scores for every
                                         pole, 3-level MultiIndex
                                         (category, sentence, pole)
                "class_means"            DataFrame with rows
                                         (neg_target, pos_target, nuisance)
                                         and columns (LD1, LD2)
                "lda_vectors_pca"        ndarray (2, n_pca_components):
                                         LD directions in PCA space
                "lda_vectors_emb"        ndarray (2, emb_dim): LD directions
                                         back-projected to embedding space
                "eigenvalue_ratio"       Series – fraction of between-class
                                         variance on LD1 and LD2
                "pca_components"         ndarray (n_pca_components, emb_dim)
                "pca_explained_variance" ndarray of per-PC variance fractions
        """
        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling analyze_polar_pairs_pca_lda.")
        if target_cat not in self.polar_cats:
            raise ValueError(f"target_cat '{target_cat}' not found in polar_cats {self.polar_cats}.")

        P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats = \
            self._embed_and_project_pca(n_pca_components, center)

        return self._fit_lda_for_target(
            target_cat, P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats
        )

    def analyze_polar_pairs_pca_lda_all(
        self,
        n_pca_components: int = 10,
        center: bool = True,
    ) -> dict:
        """PCA → LDA for all polar_cats simultaneously.

        Embeds poles and runs PCA once, then fits a separate 3-class LDA
        for each category in polar_cats.

        Args:
            n_pca_components: Number of PCA components fed into each LDA.
            center: Whether to mean-centre the differential matrix before PCA.

        Returns:
            dict mapping each polar_cat name to its lda_result dict
            (same structure as analyze_polar_pairs_pca_lda).
        """
        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling analyze_polar_pairs_pca_lda_all.")

        P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats = \
            self._embed_and_project_pca(n_pca_components, center)

        return {
            cat: self._fit_lda_for_target(
                cat, P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats
            )
            for cat in self.polar_cats
        }

    def _embed_and_project_pca(
        self,
        n_pca_components: int,
        center: bool,
    ):
        """Embed all polar pairs, run PCA on differentials, return signed PCA projections.

        Returns:
            P_pca:            (n_total_pairs, k) — signed positive-pole projections
            N_pca:            (n_total_pairs, k) — signed negative-pole projections
            pca_comps_signed: (k, emb_dim)
            explained_var:    (k,) fraction of variance per PC
            all_row_data:     list of (cat, pos_label, neg_label)
            all_cats:         list of category strings, one per pair
        """
        self.language_model.model.to(self.device)

        all_pos_embeds, all_neg_embeds = [], []
        all_row_data = []
        all_cats = []

        for cat, pairs in zip(self.polar_cats, self.polar_pairs):
            for pos_tuple, neg_tuple in pairs:
                pos_embed = self.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten()
                neg_embed = self.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten()
                all_pos_embeds.append(pos_embed)
                all_neg_embeds.append(neg_embed)
                all_row_data.append((cat, pos_tuple[0][:60].rstrip(), neg_tuple[0][:60].rstrip()))
                all_cats.append(cat)

        P_all = np.array(all_pos_embeds)
        N_all = np.array(all_neg_embeds)

        X_diff = P_all - N_all
        if center:
            X_diff = X_diff - X_diff.mean(axis=0)
        _, S, Vt = np.linalg.svd(X_diff, full_matrices=False)

        if len(S) < n_pca_components:
            print(f"Too many components, n_pca_components reduced to {len(S)} to avoid singular covariance matrix.")

        k = min(n_pca_components, len(S))
        pca_comps = Vt[:k]
        explained_var = S[:k] ** 2 / np.sum(S ** 2)

        P_pca = P_all @ pca_comps.T
        N_pca = N_all @ pca_comps.T

        signs = np.where(P_pca.mean(axis=0) >= N_pca.mean(axis=0), 1.0, -1.0)
        P_pca = P_pca * signs
        N_pca = N_pca * signs
        pca_comps_signed = pca_comps * signs[:, np.newaxis]

        return P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats

    def _fit_lda_for_target(
        self,
        target_cat: str,
        P_pca,
        N_pca,
        pca_comps_signed,
        explained_var,
        all_row_data,
        all_cats,
    ) -> dict:
        """Fit a 3-class LDA for one target_cat vs nuisance on pre-projected PCA data.

        Returns the same dict structure as analyze_polar_pairs_pca_lda.
        """
        import pandas as pd
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        X_lda_rows, y_lda, lda_row_meta = [], [], []
        for i, (cat, pos_label, neg_label) in enumerate(all_row_data):
            is_target = (cat == target_cat)
            X_lda_rows.append(P_pca[i])
            y_lda.append(1 if is_target else 2)
            lda_row_meta.append((cat, pos_label, "pos"))

            X_lda_rows.append(N_pca[i])
            y_lda.append(0 if is_target else 2)
            lda_row_meta.append((cat, neg_label, "neg"))

        X_lda = np.array(X_lda_rows)
        y_lda = np.array(y_lda)

        classes = [0, 1, 2]
        class_labels = {0: "neg_target", 1: "pos_target", 2: "nuisance"}

        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=2)
        lda.fit(X_lda, y_lda)

        ld_vecs = lda.scalings_[:, :2].T.copy()

        for j in range(2):
            norm = np.linalg.norm(ld_vecs[j])
            if norm > 1e-10:
                ld_vecs[j] /= norm

        lda_class_means = {int(c): lda.means_[i] for i, c in enumerate(lda.classes_)}
        for j in range(2):
            if lda_class_means[1] @ ld_vecs[j] < lda_class_means[0] @ ld_vecs[j]:
                ld_vecs[j] = -ld_vecs[j]

        col_names = ["LD1", "LD2"]
        proj = X_lda @ ld_vecs.T

        mi = pd.MultiIndex.from_tuples(lda_row_meta, names=["category", "sentence", "pole"])
        df_proj = pd.DataFrame(proj, index=mi, columns=col_names)

        stat_rows = {}
        for c in classes:
            lbl = class_labels[c]
            X_c_proj = X_lda[y_lda == c] @ ld_vecs.T
            stat_rows[(lbl, "mean")] = X_c_proj.mean(axis=0)
            stat_rows[(lbl, "sd")]   = X_c_proj.std(axis=0)
            stat_rows[(lbl, "min")]  = X_c_proj.min(axis=0)
            stat_rows[(lbl, "max")]  = X_c_proj.max(axis=0)

        df_class_means = pd.DataFrame(stat_rows, index=col_names).T
        df_class_means.index = pd.MultiIndex.from_tuples(
            df_class_means.index, names=["class", "stat"]
        )

        ev_ratio = pd.Series(
            lda.explained_variance_ratio_[:2],
            index=col_names,
            name="eigenvalue_ratio",
        )

        lda_vecs_emb = ld_vecs @ pca_comps_signed

        # --- Classification rates (evaluated in PCA space) ---
        y_pred = lda.predict(X_lda)
        classification_rates = pd.Series(
            {
                **{
                    class_labels[c]: (y_pred[y_lda == c] == c).mean()
                    for c in classes
                    if (y_lda == c).sum() > 0
                },
                "overall": (y_pred == y_lda).mean(),
            },
            name="classification_rate",
        )

        # --- 2-D proxy for DecisionBoundaryDisplay ---
        # No second fit: _LDAProjectionWrapper back-projects 2-D LD queries
        # into PCA space and delegates to the original lda.
        lda_2d = _LDAProjectionWrapper(lda, ld_vecs, proj, y_lda)

        return {
            "projections": df_proj,
            "class_means": df_class_means,
            "lda_vectors_pca": ld_vecs,
            "lda_vectors_emb": lda_vecs_emb,
            "eigenvalue_ratio": ev_ratio,
            "pca_components": pca_comps_signed,
            "pca_explained_variance": explained_var,
            "classification_rates": classification_rates,
            "lda_2d": lda_2d,
            "y_pred": y_pred,
            "y_true": y_lda,
            "class_labels": class_labels,
        }

    def orthogonalize(
        self,
        dimension_vector
        ):
        dimension_vector = np.asarray(dimension_vector).reshape(-1)

        if len(self.make_orthogonal_to) > 1:

            basis_vectors = []
            for semantic_dimension in self.make_orthogonal_to:
                vector = semantic_dimension.semantic_dimension.dimension_vector
                vector = np.asarray(vector).reshape(-1)
                basis_vectors.append(vector)

            V = np.stack(basis_vectors)   # (k, d)
            V = V.T                       # (d, k)

            U, _ = np.linalg.qr(V)        # (d, k)

            self.transformation_matrix = np.matmul(U, U.T)

            orth_complement = np.dot(self.transformation_matrix, dimension_vector)

        elif len(self.make_orthogonal_to) == 1:

            vector = np.array(self.make_orthogonal_to[0].semantic_dimension.dimension_vector)
            vector = vector.reshape(-1)

            u = vector / np.linalg.norm(vector)

            orth_complement = np.dot(dimension_vector, u) * u

        else:
            orth_complement = np.zeros_like(dimension_vector)

        epo_vector_T = dimension_vector - orth_complement

        return epo_vector_T

    def gram_schmidt_orthogonalize(self):

        '''
        Constructs an orthonormal basis from any number of 
        linearly independent vectors contained in the rows of matrix V
        '''

        # extract the number of rows in V which is equal to 
        # the dimensionality of the subspace V is a basis for
        
        basis_vectors = []

        for semantic_dimension in self.make_orthogonal_to:
            print("\n\n gram_schmidt_orthogonalize \n\n")
            print(type(semantic_dimension.semantic_dimension.dimension_vector))
            print(semantic_dimension.semantic_dimension.dimension_vector.shape)

            vector = semantic_dimension.semantic_dimension.dimension_vector
            basis_vectors.append(vector)

        V = np.vstack(basis_vectors)
        print(f"\n\nV:\n{V}")
        print(f"\n\nV.shape:\n{V.shape}")

        vec_len = V.shape[0]
        print(f"\n\nV.shape[0]:\n{vec_len}")
        dim = V.shape[1]
        print(f"\n\nV.shape[1]:\n{dim}")


        # normalize the first row of V to get the first orthonormal basis vector:
        v1 = V[:,0]
        print(f"\n\nv1:\n{v1}")
        print(f"\n\nnorm v1:\n{np.linalg.norm(v1)}")
        U = v1 / np.linalg.norm(v1)

        for i in range(1, dim):
            v = V[:,i]

            # If the subspace is two-dimensional, the computation simplifies:
            if i == 1:
                proj_v = np.dot(v.T, U) * U

            else:
                # Initialize the projection vector for v onto the current orthonormal basis U
                # Numpy arrays are not dynamically resizable (unlike pd.DataFrames), 
                # so I allocate memory for the final array size beforehand
                proj_v = np.zeros([vec_len,])

                # Compute iteratively the projection proj_j of v onto every 
                # orthonormal basis vector U[j] that was attained so far
                # and add them up to attain the projection proj_v of v onto the entire 
                # current orthonormal basis

                for j in range(i):
                    proj_j = np.dot(v.T, U[:,j]) * U[:,j]
                    proj_v += proj_j

            # Subtract the projection proj_v of v onto the current orthonormal basis and normalize
            # to attain another orthonormal basis vector
                    
            y_new = v - proj_v
            u_dim = y_new / np.linalg.norm(y_new)
            U = np.column_stack([U, u_dim])
            print(f"\n\nU.shape:\n{U.shape}")

        return U