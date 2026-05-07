import numpy as np
import torch
import collections
from typing import NamedTuple, List, Optional
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.semantic_dimension import SemanticDimension
from sklearn.metrics import precision_score, recall_score, balanced_accuracy_score

_SKL_KW = dict(average="weighted", zero_division=0)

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

    def create_epo_space(
        self,
        estimation_method: str = "lda",
        n_pca_components: int = 10,
        center: bool = True,
        clf_priors: list = None,
        precomputed_pos_embeds: list = None,
        precomputed_neg_embeds: list = None,
    ) -> dict:
        """PCA + two binary classifiers, one per sentiment polarity.

        Embeds all polar pairs, runs PCA on the differential matrix (P - N)
        once, then fits two binary LDA/QDA classifiers in PCA space:

            'pos' branch — positive-pole projections; classes = polar_cats
            'neg' branch — negative-pole projections; classes = polar_cats

        At inference, route a sentence to the branch matching its sentiment;
        the classifier predicts which polar_cat it belongs to.

        Args:
            estimation_method: 'lda' or 'qda'.
            n_pca_components:  Number of PCs fed into each classifier.
            center:            Mean-centre the differential matrix before PCA.
            clf_priors:        Optional class priors for the classifier.
            precomputed_pos_embeds: Optional list of pre-computed positive-pole
                                    embeddings, one per pair in self.polar_pairs
                                    (flat order: cat0 pairs then cat1 pairs).
                                    When supplied together with
                                    precomputed_neg_embeds, the LM is not invoked.
            precomputed_neg_embeds: Counterpart for the negative pole.

        Returns:
            dict {"pos": branch_result, "neg": branch_result}, each branch
            following the schema of _fit_lda_for_polarity.
        """
        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling create_epo_space.")
        if len(self.polar_cats) != 2:
            raise ValueError(
                f"create_epo_space requires exactly 2 polar_cats; got "
                f"{len(self.polar_cats)}: {self.polar_cats}"
            )

        P_pca, N_pca, pca_comps_signed, explained_var, all_row_data, all_cats = \
            self._embed_and_project_pca(
                n_pca_components, center,
                precomputed_pos_embeds=precomputed_pos_embeds,
                precomputed_neg_embeds=precomputed_neg_embeds,
            )

        return {
            "pos": self._fit_lda_for_polarity(
                estimation_method, "pos", P_pca, pca_comps_signed,
                explained_var, all_row_data, all_cats, priors=clf_priors,
            ),
            "neg": self._fit_lda_for_polarity(
                estimation_method, "neg", N_pca, pca_comps_signed,
                explained_var, all_row_data, all_cats, priors=clf_priors,
            ),
        }

    def _embed_and_project_pca(
        self,
        n_pca_components: int,
        center: bool,
        precomputed_pos_embeds: list = None,
        precomputed_neg_embeds: list = None,
    ):
        """Embed all polar pairs, run PCA on differentials, return signed PCA projections.

        When `precomputed_pos_embeds` and `precomputed_neg_embeds` are both
        provided, the LM embedding loop is skipped and the supplied vectors
        are used directly. Their order must match the flat walk over
        ``zip(self.polar_cats, self.polar_pairs)``.

        Returns:
            P_pca:            (n_total_pairs, k) — signed positive-pole projections
            N_pca:            (n_total_pairs, k) — signed negative-pole projections
            pca_comps_signed: (k, emb_dim)
            explained_var:    (k,) fraction of variance per PC
            all_row_data:     list of (cat, pos_label, neg_label)
            all_cats:         list of category strings, one per pair
        """
        all_row_data = []
        all_cats = []

        use_cache = (
            precomputed_pos_embeds is not None
            and precomputed_neg_embeds is not None
        )

        if use_cache:
            all_pos_embeds = list(precomputed_pos_embeds)
            all_neg_embeds = list(precomputed_neg_embeds)
            for cat, pairs in zip(self.polar_cats, self.polar_pairs):
                for pos_tuple, neg_tuple in pairs:
                    all_row_data.append((cat, pos_tuple[0][:60].rstrip(), neg_tuple[0][:60].rstrip()))
                    all_cats.append(cat)
            if len(all_pos_embeds) != len(all_cats) or len(all_neg_embeds) != len(all_cats):
                raise ValueError(
                    f"precomputed embedding count "
                    f"({len(all_pos_embeds)} pos / {len(all_neg_embeds)} neg) "
                    f"does not match active polar_pairs ({len(all_cats)})."
                )
        else:
            self.language_model.model.to(self.device)
            all_pos_embeds, all_neg_embeds = [], []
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

    def _fit_lda_for_polarity(
        self,
        estimation_method: str,
        pole: str,
        X_pca,
        pca_comps_signed,
        explained_var,
        all_row_data,
        all_cats,
        priors=None,
    ) -> dict:
        """Fit a binary LDA or QDA on one polarity's PCA projections.

        Each PCA-projected pole is one training point, labelled by its
        polar_cat. Class indices follow the order of self.polar_cats:
            0 -> polar_cats[0]
            1 -> polar_cats[1]
        """
        from sklearn.discriminant_analysis import (
            LinearDiscriminantAnalysis,
            QuadraticDiscriminantAnalysis,
        )

        cat_to_idx = {c: i for i, c in enumerate(self.polar_cats)}
        y = np.array([cat_to_idx[c] for c in all_cats])
        X = np.asarray(X_pca)
        class_labels = {i: c for c, i in cat_to_idx.items()}

        if estimation_method == "qda":
            clf = QuadraticDiscriminantAnalysis(priors=priors)
        else:
            clf = LinearDiscriminantAnalysis(
                solver="eigen", shrinkage="auto", priors=priors,
            )
        clf.fit(X, y)

        y_pred  = clf.predict(X)
        metrics = {
            "precision": precision_score(y, y_pred, **_SKL_KW),
            "recall":    recall_score(y, y_pred, **_SKL_KW),
            "accuracy":  balanced_accuracy_score(y, y_pred),
        }

        return {
            "estimation_method":      estimation_method,
            "pole":                   pole,
            "classifier":             clf,
            "pca_components":         pca_comps_signed,
            "pca_explained_variance": explained_var,
            "metrics":                metrics,
            "y_pred":                 y_pred,
            "y_true":                 y,
            "class_labels":           class_labels,
            "all_row_data":           all_row_data,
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