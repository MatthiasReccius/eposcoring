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

    "dim_confidence_concern": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"We remain confident {mask_token}.", 0, 20),
            (f"We feel good about {mask_token}.", 0, 20),
            (f"We are optimistic about {mask_token}.", 0, 20),
            (f"We are comfortable with {mask_token}.", 0, 20),
            (f"The outlook remains positive {mask_token}.", 0, 20),
            (f"The tone remains constructive {mask_token}.", 0, 20),
            (f"We feel encouraged by {mask_token}.", 0, 20),
            (f"There is confidence in {mask_token}.", 0, 20),
            (f"The sentiment remains positive {mask_token}.", 0, 20),
            (f"We maintain a positive view of {mask_token}.", 0, 20),
            (f"The company remains confident {mask_token}.", 0, 20),
            (f"The company feels good about {mask_token}.", 0, 20),
            (f"The company is optimistic about {mask_token}.", 0, 20),
            (f"The company is comfortable with {mask_token}.", 0, 20),
            (f"The company feels encouraged by {mask_token}.", 0, 20),
            (f"The company maintains a positive view of {mask_token}.", 0, 20),
            (f"Confidence is maintained {mask_token}.", 0, 20),
            (f"A positive view is maintained {mask_token}.", 0, 20),
            (f"An optimistic stance is maintained {mask_token}.", 0, 20),
            (f"A comfortable position is maintained {mask_token}.", 0, 20),
            (f"Encouragement is felt {mask_token}.", 0, 20),
            (f"A positive outlook is maintained {mask_token}.", 0, 20),
        ],
        "tokens_neg": [
            (f"We lack confidence in {mask_token}.", 0, 20),
            (f"We feel doubtful about {mask_token}.", 0, 20),
            (f"We are not confident about {mask_token}.", 0, 20),
            (f"We have doubts about {mask_token}.", 0, 20),
            (f"The outlook lacks confidence {mask_token}.", 0, 20),
            (f"The tone reflects low confidence {mask_token}.", 0, 20),
            (f"We lack conviction in {mask_token}.", 0, 20),
            (f"There is little confidence in {mask_token}.", 0, 20),
            (f"The sentiment reflects low confidence {mask_token}.", 0, 20),
            (f"We maintain a low-confidence view of {mask_token}.", 0, 20),
            (f"The company lacks confidence in {mask_token}.", 0, 20),
            (f"The company feels doubtful about {mask_token}.", 0, 20),
            (f"The company is not confident about {mask_token}.", 0, 20),
            (f"The company has doubts about {mask_token}.", 0, 20),
            (f"The company lacks conviction in {mask_token}.", 0, 20),
            (f"The company maintains a low-confidence view of {mask_token}.", 0, 20),
            (f"Confidence is lacking {mask_token}.", 0, 20),
            (f"Confidence is low {mask_token}.", 0, 20),
            (f"Conviction is lacking {mask_token}.", 0, 20),
            (f"Doubt is present {mask_token}.", 0, 20),
            (f"Confidence is absent {mask_token}.", 0, 20),
            (f"A lack of confidence is evident {mask_token}.", 0, 20),        ],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_01": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We remain confident {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We lack confidence in {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_02": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We feel good about {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We feel doubtful about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_03": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We are optimistic about {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We are not confident about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_04": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We are comfortable with {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We have doubts about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_05": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The outlook remains positive {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The outlook lacks confidence {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_06": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The tone remains constructive {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The tone reflects low confidence {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_07": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We feel encouraged by {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We lack conviction in {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_08": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"There is confidence in {mask_token}.", 0, 20)],
        "tokens_neg": [(f"There is little confidence in {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_09": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The sentiment remains positive {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The sentiment reflects low confidence {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_10": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"We maintain a positive view of {mask_token}.", 0, 20)],
        "tokens_neg": [(f"We maintain a low-confidence view of {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_11": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company remains confident {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company lacks confidence in {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_12": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company feels good about {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company feels doubtful about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_13": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company is optimistic about {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company is not confident about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_14": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company is comfortable with {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company has doubts about {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_15": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company feels encouraged by {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company lacks conviction in {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_16": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"The company maintains a positive view of {mask_token}.", 0, 20)],
        "tokens_neg": [(f"The company maintains a low-confidence view of {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_17": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"Confidence is maintained {mask_token}.", 0, 20)],
        "tokens_neg": [(f"Confidence is lacking {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_18": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"A positive view is maintained {mask_token}.", 0, 20)],
        "tokens_neg": [(f"Confidence is low {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_19": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"An optimistic stance is maintained {mask_token}.", 0, 20)],
        "tokens_neg": [(f"Conviction is lacking {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_20": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"A comfortable position is maintained {mask_token}.", 0, 20)],
        "tokens_neg": [(f"Doubt is present {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_21": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"Encouragement is felt {mask_token}.", 0, 20)],
        "tokens_neg": [(f"Confidence is absent {mask_token}.", 0, 20)],
        "layers": [-1],
        "concatenate_blocks": True,
    },

    "dim_confidence_concern_22": {
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [(f"A positive outlook is maintained {mask_token}.", 0, 20)],
        "tokens_neg": [(f"A lack of confidence is evident {mask_token}.", 0, 20)],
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
            (f"happy about {mask_token}", 0, 10),
            (f"optimistic about {mask_token}", 0, 10),
            (f"confident about {mask_token}", 0, 10),
        ],
        "tokens_neg": [
            (f"unhappy about {mask_token}", 0, 10),
            (f"pessimistic about {mask_token}", 0, 10),
            (f"unconfident about {mask_token}", 0, 10),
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
            (f"Revenue increased by {mask_token}.", 0, 20),
            (f"Net income rose by {mask_token}.", 0, 20),
            (f"Margins expanded by {mask_token}.", 0, 20),
            (f"Results exceeded expectations by {mask_token}.", 0, 20),
            (f"Guidance was revised upward to {mask_token}.", 0, 20),
            (f"A profit of {mask_token} was reported.", 0, 20),
            (f"Earnings per share exceeded expectations by {mask_token}.", 0, 20),
            (f"Growth accelerated to {mask_token}.", 0, 20),
            (f"Cash flow reached {mask_token}.", 0, 20),
            (f"Costs decreased by {mask_token}.", 0, 20),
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
    },

}


EPO_DIMENSIONS = {

    "epo_dim_substance": {
        "ortho_method": "pca",
        "sent_pos": "",
        "sent_neg": "",
        "tokens_pos": [
            (f"Revenue increased by {mask_token}.", 0, 20),
            (f"Net income rose by {mask_token}.", 0, 20),
            (f"Margins expanded by {mask_token}.", 0, 20),
            (f"Results exceeded expectations by {mask_token}.", 0, 20),
            (f"Guidance was revised upward to {mask_token}.", 0, 20),
            (f"A profit of {mask_token} was reported.", 0, 20),
            (f"Earnings per share exceeded expectations by {mask_token}.", 0, 20),
            (f"Growth accelerated to {mask_token}.", 0, 20),
            (f"Cash flow reached {mask_token}.", 0, 20),
            (f"Costs decreased by {mask_token}.", 0, 20),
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

    "epo_dim_pca": {
        "sent_pos": "",
        "sent_neg": "",
        "polar_cats": ["substance", "agency", "feel"],
        "polar_pairs": [
            [
            ((f"Revenue increased by {mask_token}.", 0, 20),(f"Revenue declined by {mask_token}.", 0, 20)),
            ((f"Net income rose by {mask_token}.", 0, 20),(f"Net income fell by {mask_token}.", 0, 20)),
            ((f"Margins expanded by {mask_token}.", 0, 20),(f"Margins contracted by {mask_token}.", 0, 20)),
            ((f"Results exceeded expectations by {mask_token}.", 0, 20),(f"Results came in below expectations by {mask_token}.", 0, 20)),
            ((f"Guidance was revised upward to {mask_token}.", 0, 20),(f"Guidance was revised downward to {mask_token}.", 0, 20)),
            ((f"A profit of {mask_token} was reported.", 0, 20),(f"A loss of {mask_token} was reported.", 0, 20)),
            ((f"Earnings per share exceeded expectations by {mask_token}.", 0, 20),(f"Earnings per share missed expectations by {mask_token}.", 0, 20)),
            ((f"Growth accelerated to {mask_token}.", 0, 20),(f"Growth decelerated to {mask_token}.", 0, 20)),
            ((f"Cash flow reached {mask_token}.", 0, 20),(f"Cash flow turned negative at {mask_token}.", 0, 20)),
            ((f"Costs decreased by {mask_token}.", 0, 20),(f"Costs increased by {mask_token}.", 0, 20)),
            ],

            [
            ((f"Actions were taken {mask_token}.",0,20),(f"No actions were taken {mask_token}.",0, 20)),
            ((f"Changes were made {mask_token}.",0,20),(f"No changes were made to {mask_token}.",0, 20)),
            ((f"Something was modified {mask_token}.",0,20),(f"The organization maintained {mask_token} without modification.",0, 20)),
            ((f"Developments occurred {mask_token}.",0,20),(f"No developments occurred {mask_token}.",0, 20)),
            ((f"Initiatives were introduced {mask_token}.",0,20),(f"No new initiatives were introduced {mask_token}.",0, 20)),
            ((f"Adjustments were made {mask_token}.",0,20),(f"No adjustments were made to {mask_token}.",0, 20)),
            ((f"Updates were issued {mask_token}.",0,20),(f"No updates were issued {mask_token}.",0, 20)),
            ((f"Changes are anticipated {mask_token}.",0,20),(f"Management does not anticipate any changes {mask_token}.",0, 20)),
            ((f"Actions are planned {mask_token}.",0,20),(f"The company has no plans to pursue {mask_token}.",0, 20)),
            ((f"Actions are under consideration {mask_token}.",0,20),(f"No actions are currently under consideration {mask_token}.",0, 20)),
            ],

            [
            ((f"We remain confident {mask_token}.", 0, 20),(f"We lack confidence in {mask_token}.", 0, 20)),
            ((f"We feel good about {mask_token}.", 0, 20),(f"We feel doubtful about {mask_token}.", 0, 20)),
            ((f"We are optimistic about {mask_token}.", 0, 20),(f"We are not confident about {mask_token}.", 0, 20)),
            ((f"We are comfortable with {mask_token}.", 0, 20),(f"We have doubts about {mask_token}.", 0, 20)),
            ((f"The outlook remains positive {mask_token}.", 0, 20),(f"The outlook lacks confidence {mask_token}.", 0, 20)),
            ((f"The tone remains constructive {mask_token}.", 0, 20),(f"The tone reflects low confidence {mask_token}.", 0, 20)),
            ((f"We feel encouraged by {mask_token}.", 0, 20),(f"We lack conviction in {mask_token}.", 0, 20)),
            ((f"There is confidence in {mask_token}.", 0, 20),(f"There is little confidence in {mask_token}.", 0, 20)),
            ((f"The sentiment remains positive {mask_token}.", 0, 20),(f"The sentiment reflects low confidence {mask_token}.", 0, 20)),
            ((f"We maintain a positive view of {mask_token}.", 0, 20),(f"We maintain a low-confidence view of {mask_token}.", 0, 20)),
            ((f"The company remains confident {mask_token}.", 0, 20),(f"The company lacks confidence in {mask_token}.", 0, 20)),
            ((f"The company feels good about {mask_token}.", 0, 20),(f"The company feels doubtful about {mask_token}.", 0, 20)),
            ((f"The company is optimistic about {mask_token}.", 0, 20),(f"The company is not confident about {mask_token}.", 0, 20)),
            ((f"The company is comfortable with {mask_token}.", 0, 20),(f"The company has doubts about {mask_token}.", 0, 20)),
            ((f"The company feels encouraged by {mask_token}.", 0, 20),(f"The company lacks conviction in {mask_token}.", 0, 20)),
            ((f"The company maintains a positive view of {mask_token}.", 0, 20),(f"The company maintains a low-confidence view of {mask_token}.", 0, 20)),
            ((f"Confidence is maintained {mask_token}.", 0, 20),(f"Confidence is lacking {mask_token}.", 0, 20)),
            ((f"A positive view is maintained {mask_token}.", 0, 20),(f"Confidence is low {mask_token}.", 0, 20)),
            ((f"An optimistic stance is maintained {mask_token}.", 0, 20),(f"Conviction is lacking {mask_token}.", 0, 20)),
            ((f"A comfortable position is maintained {mask_token}.", 0, 20),(f"Doubt is present {mask_token}.", 0, 20)),
            ((f"Encouragement is felt {mask_token}.", 0, 20),(f"Confidence is absent {mask_token}.", 0, 20)),
            ((f"A positive outlook is maintained {mask_token}.", 0, 20),(f"A lack of confidence is evident {mask_token}.", 0, 20)),
            ],
            ],
        "layers": [-1],
        "concatenate_blocks": True,
        "make_orthogonal_to": [],
    },

"fomc_dim_pca": {
        "sent_pos": "",
        "sent_neg": "",
        "polar_cats": ["real_economy", "inflation"],
        "polar_pairs": [
            [
            (("Payrolls increased by {mask_token}.", 0, 50), ("Payrolls declined by {mask_token}.", 0, 50)),
            (("Payrolls are well above the consensus forecast.", 0, 50), ("Payrolls are well below the consensus forecast.", 0, 50)),
            (("Real GDP growth expanded to an annualized rate of {mask_token}.", 0, 50), ("Real GDP growth contracted to an annualized rate of {mask_token}.", 0, 50)),
            (("Real GDP growth increased in {mask_token}.", 0, 50), ("Real GDP growth declined in {mask_token}.", 0, 50)),
            (("Retail sales advanced by {mask_token}.", 0, 50), ("Retail sales declined by {mask_token}.", 0, 50)),
            (("Business fixed investment expanded by {mask_token}.", 0, 50), ("Business fixed investment contracted by {mask_token}.", 0, 50)),
            (("Bank lending to businesses accelerated in {mask_token}.", 0, 50), ("Bank lending to business tightened in {mask_token}.", 0, 50)),
            (("The labor force participation rate climbed to {mask_token}.", 0, 50), ("The labor force participation rate declined to {mask_token}.", 0, 50)),
            (("The labor force participation rate hit its highest level since {mask_token}.", 0, 50), ("The labor force participation rate hit its lowest level since {mask_token}.", 0, 50)),
            (("The ISM manufacturing index returned to expansionary territory.", 0, 50), ("The ISM manufacturing index returned to contractionary territory.", 0, 50)),
            (("The ISM manufacturing index has risen to {mask_token}.", 0, 50), ("The ISM manufacturing has fallen to {mask_token}.", 0, 50)),
            (("Housing starts surged.", 0, 50), ("Housing starts plunged.", 0, 50)),
            (("We saw the largest monthly increase in housing starts in {mask_token}.", 0, 50), ("We saw the largest monthly decrease in housing starts in {mask_token}..", 0, 50)),
            (("The Beige Book reports across all twelve Districts noted strong activity.", 0, 50), ("The Beige Book reports across all twelve Districts noted weak activity.", 0, 50)),
            (("Export volumes expanded {mask_token} in the quarter.", 0, 50), ("Export volumes declined {mask_token} in the quarter.", 0, 50)),
            (("The expansion in export volumes is consistent with improving demand conditions.", 0, 50), ("The decline in export volumes is consistent with weakening demand conditions.", 0, 50)),
            (("Job openings rose to {mask_token}.", 0, 50), ("Job openings fell to {mask_token}.", 0, 50)),
            (("Job openings point a to strong underlying demand for labor.", 0, 50), ("Job openings point to a significant cooling in labor demand.", 0, 50)),
            (("Real disposable personal income grew {mask_token}.", 0, 50), ("Real disposable personal income declined {mask_token}.", 0, 50)),
            (("The growth in real disposable personal income supports consumptive spending of households.", 0, 50), ("The decline in real disposable personal reduces consumptive spending of households.", 0, 50)),
            (("Gains in industrial production are spread across {mask_token}.", 0, 50), ("Declines in industrial productions are spread across {mask_token}.", 0, 50)),
            (("Industrial production rose {mask_token}.", 0, 50), ("Industrial production fell {mask_token}.", 0, 50)),
            (("Consumer confidence rose to {mask_token}.", 0, 50), ("Consumer confidence fell to {mask_token}.", 0, 50)),
            (("Consumer confidence reached its highest reading since {mask_token}.", 0, 50), ("Consumer confidence reached its lowest reading since {mask_token}.", 0, 50)),
            (("The unemployment rate edged down to {mask_token}.", 0, 50), ("The unemployment rate climbed to {mask_token}.", 0, 50)),
            (("Initial jobless claims fell to the lowest level in {mask_token}.", 0, 50), ("Initial jobless claims rose to the highest level in {mask_token}.", 0, 50)),
            (("Initial jobless claims fell to {mask_token}.", 0, 50), ("Initial jobless claims rose to {mask_token}", 0, 50)),
            (("Productivity growth came in at {mask_token} annualized.", 0, 50), ("Productivity growth came in at {mask_token} annualized.", 0, 50)),
            (("Productivity growth is well above its long-run average.", 0, 50), ("Productivity growth is well below its long-run average.", 0, 50)),
            (("The services PMI rose to {mask_token}.", 0, 50), ("The services PMI fell to {mask_token}.", 0, 50)),
            (("The services PMI indicates robust activity in the non-manufacturing sector.", 0, 50), ("The services PMI indicates a contraction in the non-manufacturing sector.", 0, 50)),
            (("The quits rate rose to {mask_token}.", 0, 50), ("The quits rate fell to {mask_token}.", 0, 50)),
            (("We observe rising worker confidence in labor market opportunities.", 0, 50), ("We observe declining worker confidence in labor market opportunities.", 0, 50)),
            (("Orders for nondefense capital goods rose {mask_token}.", 0, 50), ("Orders for nondefense capital goods fell {mask_token}.", 0, 50)),
            (("Orders for nondefense capital goods signal strong investment momentum.", 0, 50), ("Orders for nondefense capital goods signal a pullback in investment momentum.", 0, 50)),
            ],

            [
            (("Headline CPI inflation decreased to {mask_token} year-over-year.", 0, 50), ("Headline CPI inflation increased to {mask_token} year-over-year.", 0, 50)),
            (("Core PCE inflation declined to {mask_token}.", 0, 50), ("Core PCE inflation rose to {mask_token}.", 0, 50)),
            (("Survey measures of long-run inflation expectations remain well anchored near {mask_token}.", 0, 50), ("Survey measures of long-run inflation expectations climbed to {mask_token}.", 0, 50)),
            (("Producer price inflation eased to {mask_token} year-over-year, pointing to diminishing pressures on consumer prices.", 0, 50), ("Producer price inflation climbed to {mask_token} year-over-year, pointing to increasing pressures on consumer prices.", 0, 50)),
            (("The diffusion index of CPI components rising faster than {mask_token} fell to its lowest level since 2020, indicating that inflation is becoming less broad-based.", 0, 50), ("The share of CPI components rising faster than {mask_token} increased to {mask_token}, indicating that inflation has become very broadly distributed.", 0, 50)),
            (("Shelter cost inflation decelerated meaningfully, falling to a {mask_token} annual rate.", 0, 50), ("Shelter inflation accelerated meaningfully, rising to a {mask_token} annual rate.", 0, 50)),
            (("Unit labor cost growth slowed to {mask_token} annualized, below the pace consistent with {mask_token} inflation.", 0, 50), ("Unit labor cost growth accelerated to {mask_token} annualized, a pace well in excess of that consistent with {mask_token} inflation.", 0, 50)),
            (("Global supply chain pressures are low.", 0, 50), ("Global supply chain pressures are elevated.", 0, 50)),
            (("Supercore services inflation, which is sensitive to labor costs, declined to {mask_token}.", 0, 50), ("Supercore services inflation, which is sensitive to labor costs, rose to {mask_token}.", 0, 50)),
            (("Our inflation forecast has been revised downward.", 0, 50), ("Our inflation forecast has been revised upward.", 0, 50)),
            (("Core goods prices fell {mask_token}, extending their disinflationary trend.", 0, 50), ("Core goods prices rose {mask_token}, reversing their disinflationary trend.", 0, 50)),
            (("Energy prices declined {mask_token}, providing a tailwind to headline disinflation.", 0, 50), ("Energy prices surged {mask_token}, providing upward impetus to headline inflation.", 0, 50)),
            (("Wage growth decelerated to {mask_token}, a pace consistent with the inflation objective.", 0, 50), ("Wage growth accelerated to {mask_token}, a pace inconsistent with the inflation objective.", 0, 50)),
            (("Import prices declined, easing pressure on the domestic price level.", 0, 50), ("Import prices surged, adding pressure to the domestic price level.", 0, 50)),
            (("Inflation has become less persistent, reducing the risk of a wage-price spiral.", 0, 50), ("Inflation has become more persistent, raising the risk of a wage-price spiral.", 0, 50)),
            (("Food prices were unchanged, suggesting normalization in grocery cost pressures.", 0, 50), ("Food prices rose {mask_token}, keeping grocery cost pressures elevated.", 0, 50)),
            (("Market-based inflation compensation declined to {mask_token}, consistent with the Committee's target.", 0, 50), ("Market-based inflation compensation rose to {mask_token}, above levels consistent with the Committee's target.", 0, 50)),
            (("The median CPI decelerated to {mask_token}, its lowest reading in {mask_token}.", 0, 50), ("The median CPI accelerated to {mask_token}, its highest reading in {mask_token}.", 0, 50)),
            (("The share of firms planning price increases fell to {mask_token}, near its pre-pandemic average.", 0, 50), ("The share of firms planning price increases rose to {mask_token}, well above its pre-pandemic average.", 0, 50)),
            (("Rental vacancy rates rose to {mask_token}, pointing to continued moderation in shelter inflation ahead.", 0, 50), ("Rental vacancy rates fell to {mask_token}, pointing to sustained upward pressure on shelter inflation ahead.", 0, 50)),
        ],
        ],
        "layers": [-1],
        "concatenate_blocks": True,
        "make_orthogonal_to": [],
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
            "sem_dim_substance",
        ],
    },
}