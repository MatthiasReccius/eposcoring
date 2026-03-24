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

    "dim_agency": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Actions were taken {mask_token}.",0,20),
            (f"Changes were made {mask_token}.",0,20),
            (f"Something was modified {mask_token}.",0,20),
            (f"Developments occurred {mask_token}.",0,20),
            (f"Initiatives were introduced {mask_token}.",0,20),
            (f"Adjustments were made {mask_token}.",0,20),
            (f"Updates were issued {mask_token}.",0,20),
            (f"Changes are anticipated {mask_token}.",0,20),
            (f"Actions are planned {mask_token}.",0,20),
            (f"Actions are under consideration {mask_token}.",0,20),
        ],
        "tokens_neg": [
            (f"No actions were taken {mask_token}.",0, 20),
            (f"No changes were made to {mask_token}.",0, 20),
            (f"The organization maintained {mask_token} without modification.",0, 20),
            (f"No new initiatives were introduced {mask_token}.",0, 20),
            (f"No developments occurred {mask_token}.",0, 20),
            (f"No adjustments were made to {mask_token}.",0, 20),
            (f"No updates were issued {mask_token}.",0, 20),
            (f"Management does not anticipate any changes {mask_token}.",0, 20),
            (f"The company has no plans to pursue {mask_token}.",0, 20),
            (f"No actions are currently under consideration {mask_token}.",0, 20)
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
            (f"Revenue declined by {mask_token}.", 0, 20),
            (f"Net income fell by {mask_token}.", 0, 20),
            (f"Margins contracted by {mask_token}.", 0, 20),
            (f"Results came in below expectations by {mask_token}.", 0, 20),
            (f"Guidance was revised downward to {mask_token}.", 0, 20),
            (f"A loss of {mask_token} was reported.", 0, 20),
            (f"Earnings per share missed expectations by {mask_token}.", 0, 20),
            (f"Growth decelerated to {mask_token}.", 0, 20),
            (f"Cash flow turned negative at {mask_token}.", 0, 20),
            (f"Costs increased by {mask_token}.", 0, 20),
        ],
        "layers": [-1],
        "concatenate_blocks": True,
        "make_orthogonal_to": [
            "dim_confidence",
            "dim_happiness",
            "dim_optimism",
            "dim_agency", 
            "dim_in_vocab_avg",
        ],
    },

    "epo_dim_agency": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Actions were taken {mask_token}.",0,20),
            (f"Changes were made {mask_token}.",0,20),
            (f"Something was modified {mask_token}.",0,20),
            (f"Developments occurred {mask_token}.",0,20),
            (f"Initiatives were introduced {mask_token}.",0,20),
            (f"Adjustments were made {mask_token}.",0,20),
            (f"Updates were issued {mask_token}.",0,20),
            (f"Changes are anticipated {mask_token}.",0,20),
            (f"Actions are planned {mask_token}.",0,20),
            (f"Actions are under consideration {mask_token}.",0,20),
        ],
        "tokens_neg": [
            (f"No actions were taken {mask_token}.",0, 20),
            (f"No changes were made to {mask_token}.",0, 20),
            (f"The organization maintained {mask_token} without modification.",0, 20),
            (f"No new initiatives were introduced {mask_token}.",0, 20),
            (f"No developments occurred {mask_token}.",0, 20),
            (f"No adjustments were made to {mask_token}.",0, 20),
            (f"No updates were issued {mask_token}.",0, 20),
            (f"Management does not anticipate any changes {mask_token}.",0, 20),
            (f"The company has no plans to pursue {mask_token}.",0, 20),
            (f"No actions are currently under consideration {mask_token}.",0, 20)
        ],
        "layers": [-1],
        "concatenate_blocks": True,
        "make_orthogonal_to": [
            "dim_substance_neg",
            "dim_substance_pos",
        ],
    },
}