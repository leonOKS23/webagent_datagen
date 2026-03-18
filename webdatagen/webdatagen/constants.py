AUTH_POLICIES = {"skip", "fail", "preconfigured"}
SIDE_EFFECT_POLICIES = {"allow_all", "block_mutations", "dry_run"}
EVALUATION_MODES = {"url_only", "full"}
HTML_STORAGE_MODES = {"full", "truncated", "elements_only"}
URL_MATCH_FNS = {
    "url_included_match",
    "url_exactly_match",
    "url_semantic_match",
}
ELEMENT_MATCH_FNS = {
    "element_path_exactly_match",
    "element_value_exactly_match",
    "element_value_semantic_match",
}
