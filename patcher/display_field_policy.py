"""Only localized display fields may participate in source matching.

Object IDs and array positions are intentionally absent from this policy.
Game commands, lookup IDs, enum values and conditions must remain original.
"""
import re

POLICY_VERSION = "display-fields-v1"
PARAM_FIELDS = {
    "bossstatus": "Name",
    "char": "Name",
    "data_enemyattack": "Name Info MessageID",
    "data_equipment": "Name SortName Text1 Text2",
    "data_item": "Name Text1 Text2",
    "data_playerattack": "Name Ruby Info Text1",
    "date_material": "Name Text1",
    "dictionarybattleguide": "Term Genre Contents",
    "dictionarymain": "Term Genre Contents LINK[] SortName",
    "enemydictionary": "Name SortName",
    "enemystatus": "Name",
    "fevidlist": "SpeakText",
    "freequest": "Client MapName QuestName QuestText",
    "haluadvice": "AdviceText",
    "halucircuit_data": "Name CircuitDescription Disclosure_Description_Array[]",
    "mapinformation": "MapName",
    "musicboxbgmlist": "DebugMenuName DebugInfoText",
    "playerskillcomp": "Name",
    "str_battle": "text", "str_character": "text", "str_choices": "text",
    "str_common": "text", "str_dialog": "text", "str_menu": "text",
    "str_quest": "text", "trophy_data": "name text",
    "worldmappurposeiconactivation": "Name",
}
SHEET_FIELDS = {
    "utrpg_equipmentshoppoint": "Text1",
    "utrpg_haluattackrank": "Text",
    "utrpg_information": "Text",
    "utrpg_unittable": "Name SortName",
}

def normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())

SCHEMAS = {
    normalized_name(name): {"param[]." + field for field in fields.split()}
    for name, fields in PARAM_FIELDS.items()
}
SCHEMAS.update({
    normalized_name(name): {"sheets[].list[]." + field for field in fields.split()}
    for name, fields in SHEET_FIELDS.items()
})

def is_display_field(rel_dir: str, field_path: str, object_name: str = "") -> bool:
    path = re.sub(r"\[\d+\]", "[]", field_path)
    asset = rel_dir.replace("\\", "/").rsplit("/", 1)[-1]
    if asset.startswith("scenarios_") or object_name.lower().startswith("scenarios_"):
        return path == "param[].messageText"
    # m_Name permits scanning a known schema even if its folder was moved.
    for name in (object_name, asset):
        allowed = SCHEMAS.get(normalized_name(name))
        if allowed is not None:
            return path in allowed
    return False
