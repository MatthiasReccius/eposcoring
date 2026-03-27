import numpy as np
import torch
import collections
from typing import NamedTuple, List, Optional
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.semantic_dimension import SemanticDimension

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
                "category_means"     DataFrame (category x PCs) with 3-level
                                     row MultiIndex (category, pole, stat)
                                     where stat is "mean" or "sd"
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

        # --- per-category mean and SD loadings split by pole ---
        category_arr = np.array(category_list)
        stat_data = {}
        for cat in self.polar_cats:
            mask = category_arr == cat
            stat_data[(cat, "pos", "mean")] = pos_loadings[mask].mean(axis=0)
            stat_data[(cat, "pos", "sd")]   = pos_loadings[mask].std(axis=0)
            stat_data[(cat, "neg", "mean")] = neg_loadings[mask].mean(axis=0)
            stat_data[(cat, "neg", "sd")]   = neg_loadings[mask].std(axis=0)

        df_means = pd.DataFrame(stat_data, index=col_names).T
        df_means.index = pd.MultiIndex.from_tuples(df_means.index, names=["category", "pole", "stat"])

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

    def analyze_polar_pairs_pca_per_cat(self, n_components: int = 10, center: bool = True,
                                        orthogonalize_pc1: bool = False,
                                        n_orth_components: int = 1,
                                        n_orthogonalized_pcs: int = 1) -> dict:
        """Runs a separate PCA for each polar_cat and projects all poles onto it.

        For each category:
            - PCA axes are estimated from that category's differential vectors only.
            - All poles from ALL categories are then projected onto those axes.

        This lets you see whether a category's own principal directions also
        separate the other categories, and vice versa.

        Sign convention: each PC is flipped so that, among the pairs belonging
        to the fitting category only, positive poles project higher than negative
        poles on average. Poles from other categories are projected as-is.

        Args:
            n_components: Number of PCs to retain per category PCA.
            center: Whether to mean-centre each category's differential matrix
                    before SVD.
            orthogonalize_pc1: If True, the first n_orthogonalized_pcs PCs of
                    each category are individually orthogonalized against the
                    first n_orth_components PCs of every other category,
                    renormalized, and prepended as "PC1_orth", "PC2_orth", …
                    in the output — the original PCs are retained unchanged.
            n_orth_components: Number of leading PCs from each other category
                    to orthogonalize against. Default is 1 (PC1 only).
            n_orthogonalized_pcs: How many of this category's own leading PCs
                    to orthogonalize and prepend. Default is 1 (PC1 only).

        Returns:
            dict keyed by category name. Each value is itself a dict with:
                "loadings"           DataFrame of individual pole projections for
                                     ALL categories, 3-level MultiIndex
                                     (category, sentence, pole)
                "category_means"     DataFrame of mean and SD projections per
                                     category and pole for ALL categories,
                                     3-level row MultiIndex (category, pole, stat)
                                     where stat is "mean" or "sd"
                "explained_variance" Series of fraction of total variance per PC
                                     (relative to this category's own PCA)
        """
        import pandas as pd

        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling analyze_polar_pairs_pca_per_cat.")

        self.language_model.model.to(self.device)

        # --- embed every pole once upfront ---
        all_pos_embeds = []
        all_neg_embeds = []
        all_row_data = []     # (category, pos_label, neg_label)
        all_cats = []
        cat_slices = {}       # cat -> slice into the above lists

        idx = 0
        for cat, pairs in zip(self.polar_cats, self.polar_pairs):
            start = idx
            for pos_tuple, neg_tuple in pairs:
                pos_embed = self.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten()
                neg_embed = self.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten()
                all_pos_embeds.append(pos_embed)
                all_neg_embeds.append(neg_embed)
                all_row_data.append((cat, pos_tuple[0][:60].rstrip(), neg_tuple[0][:60].rstrip()))
                all_cats.append(cat)
                idx += 1
            cat_slices[cat] = slice(start, idx)

        P_all = np.array(all_pos_embeds)   # (n_total_pairs, emb_dim)
        N_all = np.array(all_neg_embeds)
        cat_arr = np.array(all_cats)

        # --- pre-compute leading PCs for every category (for optional orthogonalization) ---
        # store max(n_orth_components, n_orthogonalized_pcs) PCs per category
        n_pre = max(n_orth_components, n_orthogonalized_pcs)
        cat_components = {}   # cat -> (n_pre, emb_dim)
        for cat in self.polar_cats:
            sl = cat_slices[cat]
            X_pre = P_all[sl] - N_all[sl]
            if center:
                X_pre = X_pre - X_pre.mean(axis=0)
            _, _, Vt_pre = np.linalg.svd(X_pre, full_matrices=False)
            n_keep = min(n_pre, Vt_pre.shape[0])
            cat_components[cat] = Vt_pre[:n_keep]   # (n_keep, emb_dim)

        results = {}

        for cat in self.polar_cats:
            sl = cat_slices[cat]
            X_cat = P_all[sl] - N_all[sl]       # differentials for this category only

            if center:
                X_cat = X_cat - X_cat.mean(axis=0)

            U, S, Vt = np.linalg.svd(X_cat, full_matrices=False)

            k = min(n_components, len(S))
            components = Vt[:k].copy()           # (k, emb_dim)

            # --- optionally prepend orthogonalized PCs as extra components ---
            if orthogonalize_pc1:
                # shared subspace to project out: first n_orth_components from each other cat
                other_vecs = np.vstack([
                    cat_components[c][:n_orth_components] for c in self.polar_cats if c != cat
                ])                                      # (n_others * n_orth_components, emb_dim)
                Q, _ = np.linalg.qr(other_vecs.T)      # (emb_dim, rank)

                n_orth = min(n_orthogonalized_pcs, cat_components[cat].shape[0])
                orth_components = []
                for j in range(n_orth):
                    pc_orth = cat_components[cat][j].copy()
                    pc_orth = pc_orth - Q @ (Q.T @ pc_orth)
                    norm = np.linalg.norm(pc_orth)
                    if norm > 1e-10:
                        pc_orth = pc_orth / norm
                    if (P_all[sl] @ pc_orth).mean() < (N_all[sl] @ pc_orth).mean():
                        pc_orth = -pc_orth
                    orth_components.append(pc_orth)

                # prepend orthogonalized PCs so they appear first in output
                components = np.vstack([np.array(orth_components), components])  # (n_orth+k, emb_dim)

            # project ALL poles onto this category's PC axes
            pos_loadings_all = P_all @ components.T
            neg_loadings_all = N_all @ components.T

            # sign convention: positive poles of the fitting category should score higher
            pos_fit = pos_loadings_all[sl]
            neg_fit = neg_loadings_all[sl]
            signs = np.where(
                pos_fit.mean(axis=0) >= neg_fit.mean(axis=0), 1.0, -1.0
            )
            # orthogonalized PCs signs are already set above; lock them
            if orthogonalize_pc1:
                signs[:n_orth] = 1.0
            pos_loadings_all = pos_loadings_all * signs
            neg_loadings_all = neg_loadings_all * signs

            explained_var = S[:k] ** 2 / np.sum(S ** 2)
            col_names = [f"PC{i+1} ({ev:.1%})" for i, ev in enumerate(explained_var)]
            if orthogonalize_pc1:
                orth_names = [f"PC{j+1}_orth" for j in range(n_orth)]
                col_names = orth_names + col_names

            # --- per-pole loadings DataFrame (all categories) ---
            rows = []
            mi_tuples = []
            for i, (c, pos_label, neg_label) in enumerate(all_row_data):
                rows.append(pos_loadings_all[i])
                mi_tuples.append((c, pos_label, "pos"))
                rows.append(neg_loadings_all[i])
                mi_tuples.append((c, neg_label, "neg"))

            mi = pd.MultiIndex.from_tuples(mi_tuples, names=["category", "sentence", "pole"])
            df_loadings = pd.DataFrame(rows, index=mi, columns=col_names)

            # --- per-category mean and SD loadings (all categories) ---
            stat_data = {}
            for c in self.polar_cats:
                mask = cat_arr == c
                stat_data[(c, "pos", "mean")] = pos_loadings_all[mask].mean(axis=0)
                stat_data[(c, "pos", "sd")]   = pos_loadings_all[mask].std(axis=0)
                stat_data[(c, "neg", "mean")] = neg_loadings_all[mask].mean(axis=0)
                stat_data[(c, "neg", "sd")]   = neg_loadings_all[mask].std(axis=0)

            df_means = pd.DataFrame(stat_data, index=col_names).T
            df_means.index = pd.MultiIndex.from_tuples(df_means.index, names=["category", "pole", "stat"])

            n_prepended = n_orth if orthogonalize_pc1 else 0
            ev_index = col_names[n_prepended:]
            ev_series = pd.Series(explained_var, index=ev_index, name="explained_variance")

            results[cat] = {
                "loadings": df_loadings,
                "category_means": df_means,
                "explained_variance": ev_series,
            }

        return results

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