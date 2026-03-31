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
            (("Nonfarm payrolls increased by 272,000 in May, well above the consensus forecast of 185,000.", 0, 20), ("Nonfarm payrolls rose by only 12,000 in October, the weakest monthly reading since early 2020.", 0, 20)),
            (("Real GDP growth in the third quarter was revised upward to 4.9%, reflecting broad-based strength across sectors.", 0, 20), ("Real GDP contracted at an annualized rate of 1.6% in the first quarter, marking the second consecutive quarter of negative growth.", 0, 20)),
            (("Retail sales advanced 0.8% in August, with broad strength across discretionary and staple categories.", 0, 20), ("Retail sales declined 0.9% in November, falling short of expectations and suggesting consumer retrenchment.", 0, 20)),
            (("Business fixed investment expanded at an annualized rate of 7.2% in the second quarter.", 0, 20), ("Business fixed investment contracted for the third consecutive quarter, pointing to a broad pullback in capital spending.", 0, 20)),
            (("Bank lending to businesses accelerated in the first quarter, suggesting confidence in economic prospects.", 0, 20), ("Bank lending standards tightened considerably, with a net 42% of senior loan officers reporting tighter criteria for business loans.", 0, 20)),
            (("The labor force participation rate climbed to 63.4%, its highest level since before the pandemic.", 0, 20), ("The labor force participation rate declined to 62.1%, retracing earlier gains and suggesting mounting worker discouragement.", 0, 20)),
            (("The ISM manufacturing index returned to expansionary territory, rising to 52.1 from 49.6 the prior month.", 0, 20), ("The ISM manufacturing index fell to 46.7, its lowest reading since the contraction of 2015–2016.", 0, 20)),
            (("Housing starts surged 11.2% in June, the largest monthly increase in more than two years.", 0, 20), ("Housing starts plunged 14.4% in October, with single-family construction hitting a two-year low.", 0, 20)),
            (("The Beige Book reports across all twelve Districts noted moderate-to-strong activity, with few signs of deterioration.", 0, 20), ("Several Districts in the Beige Book described economic activity as declining or contracting, a pattern absent in the prior report.", 0, 20)),
            (("Export volumes expanded 4.1% in the quarter, consistent with improving global demand conditions.", 0, 20), ("Export orders declined for the fourth straight month, consistent with weakening demand from major trading partners.", 0, 20)),
            ],

            [
            (("Headline CPI inflation came in at 2.1% year-over-year in October, essentially in line with our longer-run 2% objective.", 0, 20), ("Headline CPI inflation accelerated to 5.3% year-over-year in August, well above the Committee's 2% longer-run objective.", 0, 20)),
            (("Core PCE inflation declined to 2.2% on a twelve-month basis, the closest reading to target since early in this expansion.", 0, 20), ("Core PCE inflation rose to 4.6% on a twelve-month basis, its highest reading in forty years and far above the Committee's target.", 0, 20)),
            (("Survey measures of long-run inflation expectations remain well anchored near 2.5%, offering reassurance that credibility is intact.", 0, 20), ("One-year consumer inflation expectations climbed to 5.4% in the University of Michigan survey, the highest reading since 1981.", 0, 20)),
            (("Producer price inflation eased to 1.8% year-over-year, pointing to diminishing pipeline pressures on final consumer prices.", 0, 20), ("Producer price inflation came in at 11.2% year-over-year, the fastest pace since the series was introduced in its current form.", 0, 20)),
            (("The diffusion index of CPI components rising faster than 3% fell to its lowest level since 2020, indicating that elevated inflation is becoming less broad-based.", 0, 20), ("The share of CPI components rising faster than 4% increased to 61%, indicating that elevated inflation has become very broadly distributed.", 0, 20)),
            (("Shelter cost inflation decelerated meaningfully, falling to a 4.2% annual rate as new lease rents rolled into the index.", 0, 20), ("Shelter inflation reaccelerated to 6.2% year-over-year as rent renewals and new lease rates remain elevated across major metropolitan areas.", 0, 20)),
            (("Unit labor cost growth slowed to 1.9% annualized in the second quarter, below the pace consistent with 2% inflation.", 0, 20), ("Unit labor cost growth accelerated to 6.3% annualized in the first quarter, a pace well in excess of that consistent with 2% inflation.", 0, 20)),
            (("Global supply chain pressures as measured by the New York Fed index have returned firmly to their pre-pandemic average.", 0, 20), ("Global supply chain pressure indices remained sharply elevated, pointing to continued cost-push impetus from disrupted international trade flows.", 0, 20)),
            (("Supercore services inflation, which excludes housing and is sensitive to labor costs, declined to 2.8% on a six-month annualized basis.", 0, 20), ("Supercore services inflation rose to 5.6% on a six-month annualized basis, suggesting that wage pressures are being passed through to final prices.", 0, 20)),
            (("Our staff's inflation forecast has been revised downward for the second consecutive projection exercise, reflecting continued favorable incoming data.", 0, 20), ("Our staff has revised its near-term inflation forecast upward, citing both the persistence of services inflation and a reversal in goods price trends.", 0, 20)),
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