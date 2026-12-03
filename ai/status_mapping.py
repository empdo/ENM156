
LABEL_TO_STATUS = {
    "felm4": "fault1",
    "korrm4": "normal",
    "medm8": "normal",
    "utanm8": "fault2",
    "bakgrund": "idle",
    "background": "idle",
}


# Text that is shown in the UI for each status
STATUS_NAMES = {
    "normal": "OK",
    "fault1": "Skruvar åt fel håll",   # felm4
    "fault2": "Saknar skruv",          # utanm8
    "idle": "Inaktiv",
    "not_screwdriver": "Inte skruvdragaren",   # loud, but YAMNet heard something else
    "uncertain": "Osäker – kontrollera skruven",
}


def interpret_prediction(prediction):
    status = LABEL_TO_STATUS.get(prediction, "uncertain")
    return {"label": prediction, "status": status, "meaning": STATUS_NAMES[status]}
