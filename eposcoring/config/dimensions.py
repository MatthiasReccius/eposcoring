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
            ((f"We are confident {mask_token}.", 0, 20),(f"We are not confident {mask_token}.", 0, 20)),
            ((f"We feel good about {mask_token}.", 0, 20),(f"We feel bad about {mask_token}.", 0, 20)),
            ((f"We are optimistic about {mask_token}.", 0, 20),(f"We are pessimistic about {mask_token}.", 0, 20)),
            ((f"We are comfortable with {mask_token}.", 0, 20),(f"We have doubts about {mask_token}.", 0, 20)),
            ((f"The outlook is positive {mask_token}.", 0, 20),(f"The outlook is negative {mask_token}.", 0, 20)),
            ((f"The outlook remains positive {mask_token}.", 0, 20),(f"The outlook remains negative {mask_token}.", 0, 20)),
            ((f"The outlook has turned positive {mask_token}.", 0, 20),(f"The outlook has turned negative {mask_token}.", 0, 20)),
            ((f"The tone remains constructive {mask_token}.", 0, 20),(f"The tone reflects low confidence {mask_token}.", 0, 20)),
            ((f"We feel encouraged by {mask_token}.", 0, 20),(f"We feel discouraged by {mask_token}.", 0, 20)),
            ((f"There is confidence in {mask_token}.", 0, 20),(f"There is no confidence in {mask_token}.", 0, 20)),
            ((f"The sentiment remains positive {mask_token}.", 0, 20),(f"The sentiment remains negative {mask_token}.", 0, 20)),
            ((f"The sentiment is positive {mask_token}.", 0, 20),(f"The sentiment is negative {mask_token}.", 0, 20)),
            ((f"We maintain a positive view of {mask_token}.", 0, 20),(f"We maintain a low-confidence view of {mask_token}.", 0, 20)),
            ((f"The company remains confident {mask_token}.", 0, 20),(f"The company lacks confidence in {mask_token}.", 0, 20)),
            ((f"The company feels good about {mask_token}.", 0, 20),(f"The company feels bad about {mask_token}.", 0, 20)),
            ((f"The company is optimistic about {mask_token}.", 0, 20),(f"The company is pessimistic about {mask_token}.", 0, 20)),
            ((f"The company is comfortable with {mask_token}.", 0, 20),(f"The company is uncomfortable with {mask_token}.", 0, 20)),
            ((f"The company feels encouraged by {mask_token}.", 0, 20),(f"The company lacks conviction in {mask_token}.", 0, 20)),
            ((f"The company maintains a positive view of {mask_token}.", 0, 20),(f"The company maintains a negative view of {mask_token}.", 0, 20)),
            ((f"Our confidence in {mask_token} is high.", 0, 20),(f"Confidence in {mask_token} is lacking.", 0, 20)),
            ((f"Our confidence in {mask_token} is high.", 0, 20),(f"Confidence in {mask_token} is low.", 0, 20)),
            ((f"Our confidence in {mask_token} is high.", 0, 20),(f"Conviction in {mask_token} is lacking.", 0, 20)),
            ((f"A positive outlook is maintained {mask_token}.", 0, 20),(f"A negative outlook is maintained {mask_token}.", 0, 20)),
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