"""
Dimension configuration for EPOScoring.

SEMANTIC_DIMENSIONS and EPO_DIMENSIONS are plain dicts that define the
parameters for each dimension. They are passed to build_dimensions() in
eposcoring/dimensions/factory.py.

Definition order within EPO_DIMENSIONS matters: any dimension referenced
in 'make_orthogonal_to' must appear in SEMANTIC_DIMENSIONS (or have been
built already).
"""

company_tokens = "the company"
mask_token = "<mask>"
despite_statement = "challenges impacting financial performance"


SEMANTIC_DIMENSIONS = {

    "dim_good_bad": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("Good", 0, 1),
        ],
        "tokens_neg": [
            ("Bad", 0, 1),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("Our confidence is high.", 0, 8),
        ],
        "tokens_neg": [
            ("Our confidence is low.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_2": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are confident.", 0, 8),
        ],
        "tokens_neg": [
            ("We are not confident.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_happiness": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("Our happiness is high.", 0, 8),
        ],
        "tokens_neg": [
            ("Our happiness is low.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_happiness_2": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are happy.", 0, 8),
        ],
        "tokens_neg": [
            ("We are not happy.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_optimism": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("Our optimism is high.", 0, 8),
        ],
        "tokens_neg": [
            ("Our optimism is low.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_optimism_2": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are optimistic.", 0, 8),
        ],
        "tokens_neg": [
            ("We are not optimistic.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_in_vocab_avg": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are very happy", 0, 5),
            ("We are very optimistic", 0, 5),
            ("We are very confident", 0, 5),
        ],
        "tokens_neg": [
            ("We are very unhappy", 0, 5),
            ("We are very pessimistic", 0, 5),
            ("We are very unconfident", 0, 5),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_in_vocab_1": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are very happy", 0, 5),
        ],
        "tokens_neg": [
            ("We are very unhappy", 0, 5),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_in_vocab_2": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are very optimistic", 0, 5),
        ],
        "tokens_neg": [
            ("We are very pessimistic", 0, 5),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_in_vocab_3": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            ("We are very confident", 0, 5),
        ],
        "tokens_neg": [
            ("We are very unconfident", 0, 5),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_agency": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"We will be very focused on {mask_token}", 0, 20),
            (f"We are fully committed to {mask_token}", 0, 20),
            (f"We will take decisive action on {mask_token}", 0, 20),
            (f"We will fully capitalize on {mask_token}", 0, 20),
            (f"We will be working hard towards {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            # ("We are hesitant", 0, 20),
            # ("We are indecisive", 0, 20),
            (f"We will not take decisive action on {mask_token}", 0, 20),
            (f"We will not capitalize on {mask_token}", 0, 20),
            (f"We will not be working hard towards {mask_token}", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_agency_2": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"We will be very focused on {mask_token}", 0, 20),
            # (f"We are fully committed to {mask_token}", 0, 20),
            # (f"We will take decisive action on {mask_token}", 0, 20),
            # (f"We will fully capitalize on {mask_token}", 0, 20),
            # (f"We will be working hard towards {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            ("We are hesitant", 0, 20),
            # ("We are indecisive", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_agency_3": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            # (f"We will be very focused on {mask_token}", 0, 20),
            (f"We are fully committed to {mask_token}", 0, 20),
            # (f"We will take decisive action on {mask_token}", 0, 20),
            # (f"We will fully capitalize on {mask_token}", 0, 20),
            # (f"We will be working hard towards {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            # ("We are hesitant", 0, 20),
            ("We are indecisive", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_substance_pos": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Our costs have decreased by {mask_token}", 0, 20),
            (f"Our overhead has decreased by {mask_token}", 0, 20),
            (f"Our debts have decreased by {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            (f"Our costs have increased by {mask_token}", 0, 20),
            (f"Our overhead has increased by {mask_token}", 0, 20),
            (f"Our debts have increased by {mask_token}", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_substance_neg": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Our earnings per share have increased by {mask_token}", 0, 20),
            (f"Our EPS have increased by {mask_token}", 0, 20),
            # (f"Our profits have increased by {mask_token}", 0, 20),
            # (f"Our sales have increased by {mask_token}", 0, 20),
            # (f"Our research and development has increased by {mask_token}", 0, 20),
            # (f"Our market share has increased by {mask_token}", 0, 20),
            # (f"Our earnings per share have grown by {mask_token}", 0, 20),
            # (f"Our EPS have grown by {mask_token}", 0, 20),
            # (f"Our profits have grown by {mask_token}", 0, 20),
            # (f"Our sales have grown by {mask_token}", 0, 20),
            # (f"Our research and development has grown by {mask_token}", 0, 20),
            # (f"Our market share has grown by {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            (f"Our earnings per share have decreased by {mask_token}", 0, 20),
            (f"Our EPS have decreased by {mask_token}", 0, 20),
            # (f"Our profits have decreased by {mask_token}", 0, 20),
            # (f"Our sales have decreased by {mask_token}", 0, 20),
            # (f"Our research and development has decreased by {mask_token}", 0, 20),
            # (f"Our market share has decreased by {mask_token}", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

        "sem_dim_substance": {
        "sent_pos": "",
        "sent_neg": "",
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Our costs have decreased by {mask_token}", 0, 20),
            (f"Our overhead has decreased by {mask_token}", 0, 20),
            (f"Our earnings per share have increased by {mask_token}", 0, 20),
            (f"Our EPS have increased by {mask_token}", 0, 20),
            (f"Our profits have increased by {mask_token}", 0, 20),
            (f"Our sales have increased by {mask_token}", 0, 20),
            # (f"Our research and development has increased by {mask_token}", 0, 20),
            (f"Our market share has increased by {mask_token}", 0, 20),
            # (f"Our EPS have grown by {mask_token}", 0, 20),
            # (f"Our profits have grown by {mask_token}", 0, 20),
            # (f"Our sales have grown by {mask_token}", 0, 20),
            # (f"Our research and development has grown by {mask_token}", 0, 20),
            # (f"Our market share has grown by {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            (f"Our costs have increased by {mask_token}", 0, 20),
            (f"Our overhead has increased by {mask_token}", 0, 20),
            (f"Our earnings per share have decreased by {mask_token}", 0, 20),
            (f"Our EPS have decreased by {mask_token}", 0, 20),
            (f"Our profits have decreased by {mask_token}", 0, 20),
            (f"Our sales have decreased by {mask_token}", 0, 20),
            # (f"Our research and development has decreased by {mask_token}", 0, 20),
            (f"Our market share has decreased by {mask_token}", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

}


EPO_DIMENSIONS = {

    "epo_dim_substance": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Our costs have decreased by {mask_token}", 0, 20),
            (f"Our overhead has decreased by {mask_token}", 0, 20),
            (f"Our earnings per share have increased by {mask_token}", 0, 20),
            (f"Our EPS have increased by {mask_token}", 0, 20),
            (f"Our profits have increased by {mask_token}", 0, 20),
            (f"Our sales have increased by {mask_token}", 0, 20),
            # (f"Our research and development has increased by {mask_token}", 0, 20),
            (f"Our market share has increased by {mask_token}", 0, 20),
            # (f"Our EPS have grown by {mask_token}", 0, 20),
            # (f"Our profits have grown by {mask_token}", 0, 20),
            # (f"Our sales have grown by {mask_token}", 0, 20),
            # (f"Our research and development has grown by {mask_token}", 0, 20),
            # (f"Our market share has grown by {mask_token}", 0, 20),
        ],
        "tokens_neg": [
            (f"Our costs have increased by {mask_token}", 0, 20),
            (f"Our overhead has increased by {mask_token}", 0, 20),
            (f"Our earnings per share have decreased by {mask_token}", 0, 20),
            (f"Our EPS have decreased by {mask_token}", 0, 20),
            (f"Our profits have decreased by {mask_token}", 0, 20),
            (f"Our sales have decreased by {mask_token}", 0, 20),
            # (f"Our research and development has decreased by {mask_token}", 0, 20),
            (f"Our market share has decreased by {mask_token}", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
        "make_orthogonal_to": [
            "dim_confidence",
            "dim_happiness",
            "dim_optimism",
            # "dim_confidence_2",
            # "dim_happiness_2",
            # "dim_optimism_2",
            "dim_agency", 
            # "dim_agency_2", 
            # "dim_agency_3", 
            "dim_in_vocab_1",
            "dim_in_vocab_2",
            "dim_in_vocab_3",
            "dim_in_vocab_avg",
        ],
    },

    # "epo_dim_agency": {
    #     "sent_pos": "",
    #     "sent_neg": "",
    #     "tokens_pos": [
    #         (f"We will be very focused on {mask_token}", 0, 20),
    #         (f"We are fully committed to {mask_token}", 0, 20),
    #         # (f"We will take decisive action on {mask_token}", 0, 20),
    #         # (f"We will fully capitalize on {mask_token}", 0, 20),
    #         # (f"We will be working hard towards {mask_token}", 0, 20),
    #     ],
    #     "tokens_neg": [
    #         ("We are hesitant", 0, 20),
    #         ("We are indecisive", 0, 20),
    #     ],
    #     "layers": [-1],
    #     "concatenate_blocks": True,
    #     "make_orthogonal_to": [
    #         "dim_substance_neg",
    #         "dim_substance_pos",
    #     ],
    # },
}