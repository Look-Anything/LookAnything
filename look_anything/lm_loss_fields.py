
LM_LOSS_FIELD_NAMES = (
    "fixed",
    "ambiguous_reference",
    "gaze_source_location",
    "presence_verification",
    "gaze_target_location",
    "gaze_target_description",
    "gaze_direction",
    "other_value",
)

LM_LOSS_FIELD_TO_ID = {
    name: index for index, name in enumerate(LM_LOSS_FIELD_NAMES)
}

__all__ = ["LM_LOSS_FIELD_NAMES", "LM_LOSS_FIELD_TO_ID"]
