from src.converter import *
import re
from types import SimpleNamespace


class DummyToken:
    def __init__(self, idx, form, upos, head, deprel):
        self.id = str(idx)
        self.form = form
        self.upos = upos
        self.head = str(head)
        self.deprel = deprel

    def is_multiword(self):
        return False


def make_sentence(*specs):
    return [DummyToken(*spec) for spec in specs]


sentence = make_sentence(
    (1, 'I', 'PRON', 2, 'nsubj'),
    (2, 'heard', 'VERB', 0, 'root'),
    (3, 'a', 'DET', 4, 'det'),
    (4, 'noise', 'NOUN', 2, 'obj'),
    (5, 'like', 'ADP', 6, 'case'),
    (6, 'paper', 'NOUN', 4, 'nmod'),
    (7, '.', 'PUNCT', 2, 'punct'),
)

nonproj_sentence = make_sentence(
    (1, 'That', 'PRON', 3, 'nsubj'),
    (2, 'is', 'AUX', 3, 'cop'),
    (3, 'why', 'ADV', 8, 'advmod'),
    (4, 'the', 'DET', 5, 'det'),
    (5, 'crucifixes', 'NOUN', 8, 'nsubj:pass'),
    (6, 'must', 'AUX', 8, 'aux'),
    (7, 'be', 'AUX', 8, 'aux:pass'),
    (8, 'replaced', 'VERB', 0, 'root'),
    (9, 'by', 'ADP', 11, 'case'),
    (10, 'the', 'DET', 11, 'det'),
    (11, 'image', 'NOUN', 8, 'obl'),
    (12, 'of', 'ADP', 14, 'case'),
    (13, 'our', 'PRON', 14, 'nmod:poss'),
    (14, 'Messiah', 'PROPN', 11, 'nmod'),
    (15, '.', 'PUNCT', 3, 'punct'),
    (16, '"', 'PUNCT', 3, 'punct'),
)

verb_obj_adv_sentence = make_sentence(
    (1, 'Скри', 'VERB', 0, 'root'),
    (2, 'ги', 'PRON', 1, 'obj'),
    (3, 'долу', 'ADV', 1, 'advmod'),
)

pp_sentence = make_sentence(
    (1, 'На', 'ADP', 2, 'case'),
    (2, 'враната', 'NOUN', 0, 'root'),
)

discourse_sentence = make_sentence(
    (1, 'бе', 'PART', 2, 'discourse'),
    (2, 'скри', 'VERB', 0, 'root'),
    (3, 'ги', 'PRON', 2, 'obj'),
)

discourse_vocative_sentence = make_sentence(
    (1, 'Скри', 'VERB', 0, 'root'),
    (2, 'ги', 'PRON', 1, 'obj'),
    (3, 'бе', 'INTJ', 1, 'discourse'),
    (4, 'мамо', 'NOUN', 1, 'vocative'),
)

root_interjection_nominal_sentence = make_sentence(
    (1, 'Ква-ква', 'INTJ', 2, 'discourse'),
    (2, 'патката', 'NOUN', 0, 'root'),
)

copular_sentence = make_sentence(
    (1, 'Къде', 'ADV', 0, 'root'),
    (2, 'е', 'AUX', 1, 'cop'),
    (3, 'мимито', 'NOUN', 1, 'nsubj'),
)

coordinated_pp_sentence = make_sentence(
    (1, 'На', 'ADP', 2, 'case'),
    (2, 'враната', 'NOUN', 0, 'root'),
    (3, 'и', 'CCONJ', 5, 'cc'),
    (4, 'на', 'ADP', 5, 'case'),
    (5, 'зайо', 'PROPN', 2, 'conj'),
    (6, 'байо', 'PROPN', 5, 'flat'),
)

three_conj_sentence = make_sentence(
    (1, 'plankton', 'NOUN', 0, 'root'),
    (2, 'and', 'CCONJ', 3, 'cc'),
    (3, 'microbacteria', 'NOUN', 1, 'conj'),
    (4, 'and', 'CCONJ', 5, 'cc'),
    (5, 'algae', 'NOUN', 1, 'conj'),
)

xcomp_sentence = make_sentence(
    (1, 'Моля', 'VERB', 0, 'root'),
    (2, 'те', 'PRON', 1, 'obj'),
    (3, 'изпей', 'VERB', 1, 'xcomp'),
    (4, 'песничката', 'NOUN', 3, 'obj'),
)

ccomp_sentence = make_sentence(
    (1, 'Знам', 'VERB', 0, 'root'),
    (2, 'че', 'SCONJ', 3, 'mark'),
    (3, 'пее', 'VERB', 1, 'ccomp'),
    (4, 'песничка', 'NOUN', 3, 'obj'),
)

obj_iobj_sentence = make_sentence(
    (1, 'Дай', 'VERB', 0, 'root'),
    (2, 'книгата', 'NOUN', 1, 'obj'),
    (3, 'ми', 'PRON', 1, 'iobj'),
)

iobj_obj_sentence = make_sentence(
    (1, 'Ми', 'PRON', 2, 'iobj'),
    (2, 'дай', 'VERB', 0, 'root'),
    (3, 'книгата', 'NOUN', 2, 'obj'),
)

aux_obj_sentence = make_sentence(
    (1, 'Ей', 'INTJ', 2, 'discourse'),
    (2, 'сега', 'ADV', 6, 'advmod'),
    (3, 'мама', 'NOUN', 6, 'nsubj'),
    (4, 'ще', 'AUX', 6, 'aux'),
    (5, 'го', 'PRON', 6, 'obj'),
    (6, 'донесе', 'VERB', 0, 'root'),
)

da_iobj_sentence = make_sentence(
    (1, 'да', 'PART', 3, 'aux'),
    (2, 'му', 'PRON', 3, 'iobj'),
    (3, 'направи', 'VERB', 0, 'root'),
    (4, 'хубава', 'ADJ', 5, 'amod'),
    (5, 'прическа', 'NOUN', 3, 'obj'),
)

wh_aux_sentence = make_sentence(
    (1, 'Баба', 'NOUN', 4, 'nsubj'),
    (2, 'какво', 'DET', 4, 'obj'),
    (3, 'ще', 'AUX', 4, 'aux'),
    (4, 'направи', 'VERB', 0, 'root'),
    (5, 'от', 'ADP', 6, 'case'),
    (6, 'гъбките', 'NOUN', 4, 'obl'),
)

za_kogo_sentence = make_sentence(
    (1, 'За', 'ADP', 2, 'case'),
    (2, 'кого', 'PRON', 0, 'root'),
    (3, 'са', 'AUX', 2, 'cop'),
    (4, 'тези', 'DET', 2, 'nsubj'),
)

acl_sentence = make_sentence(
    (1, 'време', 'NOUN', 0, 'root'),
    (2, 'да', 'PART', 3, 'aux'),
    (3, 'спи', 'VERB', 1, 'acl'),
)

relcl_sentence = make_sentence(
    (1, 'книгата', 'NOUN', 0, 'root'),
    (2, 'която', 'PRON', 3, 'obj'),
    (3, 'чета', 'VERB', 1, 'acl:relcl'),
)

advcl_sentence = make_sentence(
    (1, 'Пея', 'VERB', 0, 'root'),
    (2, 'когато', 'SCONJ', 3, 'mark'),
    (3, 'идва', 'VERB', 1, 'advcl'),
)

matrix_question_sentence = make_sentence(
    (1, 'Къде', 'ADV', 2, 'advmod'),
    (2, 'има', 'VERB', 0, 'root'),
    (3, 'кремче', 'NOUN', 2, 'obj'),
    (4, 'бе', 'PART', 2, 'discourse'),
    (5, 'майче', 'NOUN', 2, 'vocative'),
    (6, '?', 'PUNCT', 2, 'punct'),
)

copular_question_sentence = make_sentence(
    (1, 'Къде', 'ADV', 0, 'root'),
    (2, 'е', 'AUX', 1, 'cop'),
    (3, 'мимито', 'NOUN', 1, 'nsubj'),
    (4, '?', 'PUNCT', 1, 'punct'),
)

multiple_wh_question_sentence = make_sentence(
    (1, 'Кой', 'PRON', 3, 'nsubj'),
    (2, 'кого', 'PRON', 3, 'obj'),
    (3, 'видя', 'VERB', 0, 'root'),
    (4, '?', 'PUNCT', 3, 'punct'),
)

nonverbal_copular_split_sentence = make_sentence(
    (1, 'А', 'CCONJ', 2, 'cc'),
    (2, 'тука', 'ADV', 0, 'root'),
    (3, 'кой', 'PRON', 2, 'nsubj'),
    (4, 'е', 'AUX', 2, 'cop'),
)

negative_pp_sentence = make_sentence(
    (1, 'На', 'ADP', 2, 'case'),
    (2, 'книжката', 'NOUN', 5, 'obl'),
    (3, 'не', 'PART', 5, 'advmod'),
    (4, 'се', 'PRON', 5, 'expl'),
    (5, 'рисува', 'VERB', 0, 'root'),
)

negative_aux_sentence = make_sentence(
    (1, 'Не', 'PART', 3, 'advmod'),
    (2, 'е', 'AUX', 3, 'cop'),
    (3, 'счупено', 'VERB', 0, 'root'),
)

wh_det_noun_question_sentence = make_sentence(
    (1, 'Кое', 'DET', 2, 'det'),
    (2, 'момиченце', 'NOUN', 0, 'root'),
    (3, '?', 'PUNCT', 2, 'punct'),
)

wh_object_question_sentence = make_sentence(
    (1, 'Какво', 'DET', 2, 'obj'),
    (2, 'искаш', 'VERB', 0, 'root'),
    (3, '?', 'PUNCT', 2, 'punct'),
)

wh_vocative_question_sentence = make_sentence(
    (1, 'Какво', 'DET', 0, 'root'),
    (2, 'мамо', 'NOUN', 1, 'vocative'),
    (3, '?', 'PUNCT', 1, 'punct'),
)

wh_intj_question_sentence = make_sentence(
    (1, 'Какво', 'DET', 0, 'root'),
    (2, 'бе', 'INTJ', 1, 'discourse'),
    (3, '?', 'PUNCT', 1, 'punct'),
)

tez_koi_question_sentence = make_sentence(
    (1, 'Тез', 'PRON', 2, 'nsubj'),
    (2, 'кои', 'PRON', 0, 'root'),
    (3, 'са', 'AUX', 2, 'cop'),
    (4, 'бе', 'INTJ', 2, 'discourse'),
    (5, 'мамо', 'NOUN', 2, 'vocative'),
    (6, '?', 'PUNCT', 2, 'punct'),
)

li_sentence = make_sentence(
    (1, 'й', 'PRON', 3, 'iobj'),
    (2, 'го', 'PRON', 3, 'obj'),
    (3, 'дам', 'VERB', 0, 'root'),
    (4, 'ли', 'PART', 3, 'discourse'),
)

li_object_question_sentence = make_sentence(
    (1, 'Искаш', 'VERB', 0, 'root'),
    (2, 'ли', 'PART', 1, 'discourse'),
    (3, 'книжката', 'NOUN', 1, 'obj'),
    (4, '?', 'PUNCT', 1, 'punct'),
)

root_case_wh_question_sentence = make_sentence(
    (1, 'Саше', 'PROPN', 6, 'vocative'),
    (2, ',', 'PUNCT', 1, 'punct'),
    (3, 'на', 'ADP', 6, 'case'),
    (4, 'колко', 'ADV', 6, 'advmod'),
    (5, 'си', 'VERB', 6, 'cop'),
    (6, 'годинки', 'NOUN', 0, 'root'),
    (7, '?', 'PUNCT', 6, 'punct'),
)

PROJECTIVE_SENTENCES = [
    sentence,
    verb_obj_adv_sentence,
    pp_sentence,
    discourse_sentence,
    discourse_vocative_sentence,
    root_interjection_nominal_sentence,
    copular_sentence,
    coordinated_pp_sentence,
    three_conj_sentence,
    xcomp_sentence,
    ccomp_sentence,
    obj_iobj_sentence,
    iobj_obj_sentence,
    aux_obj_sentence,
    da_iobj_sentence,
    wh_aux_sentence,
    za_kogo_sentence,
    acl_sentence,
    relcl_sentence,
    advcl_sentence,
    matrix_question_sentence,
    copular_question_sentence,
    multiple_wh_question_sentence,
    nonverbal_copular_split_sentence,
    negative_pp_sentence,
    negative_aux_sentence,
    wh_det_noun_question_sentence,
    wh_object_question_sentence,
    wh_vocative_question_sentence,
    wh_intj_question_sentence,
    tez_koi_question_sentence,
    li_sentence,
    li_object_question_sentence,
    root_case_wh_question_sentence,
]

CONVERTERS = [
    flat_converter,
    flat_converter_og,
    left_converter,
    right_converter,
    structured_converter,
]

LABELERS = [
    get_X_nt,
    get_pos_nt,
    get_merge_pos_nt,
    get_dep_nt,
]

LEAF_RE = re.compile(r'\([^()\s]+ ([^()\s]+)\)')


def tree_yield(tree_str):
    return LEAF_RE.findall(tree_str)


def test_extract_children():
    assert extract_children(sentence, sentence[1]) == [1, 2, 4, 7]


def test_extract_left_children():
    assert extract_left_children(sentence, sentence[1]) == [1]


def test_extract_right_children():
    assert extract_right_children(sentence, sentence[1]) == [4, 7]


def test_flat_X_converter():
    assert flat_converter(sentence, sentence[1], get_X_nt).rstrip(
    ) == "(X (X I) (X heard) (X (X a) (X noise) (X (X like) (X paper))) (X .))"


def test_flat_pos_converter():
    assert flat_converter(sentence, sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (PRON I) (VERB heard) (NOUNP (DET a) (NOUN noise) (NOUNP (ADP like) (NOUN paper))) (PUNCT .))"


def test_flat_merge_pos_converter():
    assert flat_converter(sentence, sentence[1], get_merge_pos_nt).rstrip(
    ) == "(VERBP (NOUN I) (VERB heard) (NOUNP (NOUN a) (NOUN noise) (NOUNP (ADP like) (NOUN paper))) (PUNCT .))"


def test_flat_dep_converter():
    assert flat_converter(sentence, sentence[1], get_dep_nt).rstrip(
    ) == "(root (nsubj I) (root heard) (obj (det a) (obj noise) (nmod (case like) (nmod paper))) (punct .))"


def test_flat_og_pos_converter_matches_upstream():
    assert flat_converter_og(sentence, sentence[1], get_pos_nt_og).rstrip(
    ) == "(VERBP (PRONP I) (VERBP heard) (NOUNP (DETP a) (NOUNP noise) (NOUNP (ADPP like) (NOUNP paper))) (PUNCTP .))"


def test_setup_functions_supports_flat_og():
    args = SimpleNamespace(
        convert_method='flat_og',
        without_label=False,
        use_pos_label=True,
        use_merged_pos_label=False,
        use_dep_label=False,
    )
    converter, get_nt = setup_functions(args)
    assert converter is flat_converter_og
    assert get_nt is get_pos_nt_og


def test_left_X_converter():
    assert left_converter(sentence, sentence[1], get_X_nt).rstrip(
    ) == "(X (X I) (X (X (X heard) (X (X a) (X (X noise) (X (X like) (X paper))))) (X .)))"


def test_left_pos_converter():
    assert left_converter(sentence, sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (PRON I) (VERBP (VERBP (VERB heard) (NOUNP (DET a) (NOUNP (NOUN noise) (NOUNP (ADP like) (NOUN paper))))) (PUNCT .)))"


def test_left_merge_pos_converter():
    assert left_converter(sentence, sentence[1], get_merge_pos_nt).rstrip(
    ) == "(VERBP (NOUN I) (VERBP (VERBP (VERB heard) (NOUNP (NOUN a) (NOUNP (NOUN noise) (NOUNP (ADP like) (NOUN paper))))) (PUNCT .)))"


def test_left_dep_converter():
    assert left_converter(sentence, sentence[1], get_dep_nt).rstrip(
    ) == "(root (nsubj I) (root (root (root heard) (obj (det a) (obj (obj noise) (nmod (case like) (nmod paper))))) (punct .)))"


def test_right_X_converter():
    assert right_converter(sentence, sentence[1], get_X_nt).rstrip(
    ) == "(X (X (X (X I) (X heard)) (X (X (X a) (X noise)) (X (X like) (X paper)))) (X .))"


def test_right_pos_converter():
    assert right_converter(sentence, sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERBP (PRON I) (VERB heard)) (NOUNP (NOUNP (DET a) (NOUN noise)) (NOUNP (ADP like) (NOUN paper)))) (PUNCT .))"


def test_right_merge_pos_converter():
    assert right_converter(sentence, sentence[1], get_merge_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERBP (NOUN I) (VERB heard)) (NOUNP (NOUNP (NOUN a) (NOUN noise)) (NOUNP (ADP like) (NOUN paper)))) (PUNCT .))"


def test_right_dep_converter():
    assert right_converter(sentence, sentence[1], get_dep_nt).rstrip(
    ) == "(root (root (root (nsubj I) (root heard)) (obj (obj (det a) (obj noise)) (nmod (case like) (nmod paper)))) (punct .))"


def test_structured_pos_separates_subject_from_predicate():
    assert structured_converter(sentence, sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (NOUNP (PRON I)) (VERBP (VERBP (VERB heard) (NOUNP (NOUNP (DET a) (NOUN noise)) (ADPP (ADP like) (NOUNP (NOUN paper))))) (PUNCT .)))"


def test_structured_pos_groups_verb_and_object_before_trailing_adverb():
    assert structured_converter(
        verb_obj_adv_sentence, verb_obj_adv_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERB Скри) (NOUNP (PRON ги))) (ADV долу))"


def test_structured_pos_projects_adp_layer():
    assert structured_converter(pp_sentence, pp_sentence[1], get_pos_nt).rstrip(
    ) == "(ADPP (ADP На) (NOUNP (NOUN враната)))"


def test_structured_pos_keeps_case_markers_in_surface_order():
    assert structured_converter(
        coordinated_pp_sentence, coordinated_pp_sentence[1], get_pos_nt).rstrip(
    ) == "(ADPP (ADPP (ADP На) (NOUNP (NOUN враната))) (CCONJ и) (ADPP (ADP на) (NOUNP (PROPN зайо) (PROPN байо))))"


def test_structured_pos_builds_recursive_coordination():
    assert structured_converter(
        three_conj_sentence, three_conj_sentence[0], get_pos_nt).rstrip(
    ) == "(NOUNP (NOUNP (NOUN plankton) (CCONJ and) (NOUN microbacteria)) (CCONJ and) (NOUN algae))"


def test_structured_pos_attaches_discourse_high():
    assert structured_converter(
        discourse_sentence, discourse_sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (PART бе) (VERBP (VERB скри) (NOUNP (PRON ги))))"


def test_structured_pos_attaches_discourse_and_vocative_recursively():
    assert structured_converter(
        discourse_vocative_sentence, discourse_vocative_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERBP (VERB Скри) (NOUNP (PRON ги))) (INTJ бе)) (VOC (NOUN мамо)))"


def test_structured_pos_lifts_root_interjection_outside_nominal_phrase():
    assert general_converter(
        structured_converter, root_interjection_nominal_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(INTJP (INTJ Ква-ква)) (NOUNP (NOUN патката))"


def test_structured_pos_groups_copula_with_predicate():
    assert structured_converter(
        copular_sentence, copular_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (ADV Къде) (AUX е)) (NOUNP (NOUN мимито)))"


def test_structured_pos_subordinates_xcomp_to_head_verbp():
    assert structured_converter(
        xcomp_sentence, xcomp_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERB Моля) (NOUNP (PRON те))) (SBAR (VERBP (VERB изпей) (NOUNP (NOUN песничката)))))"


def test_structured_pos_maps_ccomp_to_sbar():
    assert structured_converter(
        ccomp_sentence, ccomp_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERB Знам) (SBAR (VERBP (SCONJ че) (VERBP (VERB пее) (NOUNP (NOUN песничка))))))"


def test_structured_pos_prefers_verb_plus_obj_before_iobj():
    assert structured_converter(
        obj_iobj_sentence, obj_iobj_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (VERB Дай) (NOUNP (NOUN книгата))) (NOUNP (PRON ми)))"


def test_structured_pos_keeps_surface_order_when_iobj_precedes_verb_obj():
    assert structured_converter(
        iobj_obj_sentence, iobj_obj_sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (NOUNP (PRON Ми)) (VERBP (VERB дай) (NOUNP (NOUN книгата))))"


def test_structured_pos_prefers_verb_obj_before_aux():
    assert structured_converter(
        aux_obj_sentence, aux_obj_sentence[5], get_pos_nt).rstrip(
    ) == "(VERBP (ADVP (INTJ Ей) (ADV сега)) (VERBP (NOUNP (NOUN мама)) (VERBP (AUX ще) (VERBP (NOUNP (PRON го)) (VERB донесе)))))"


def test_structured_pos_keeps_surface_yield_for_aux_obj_sentence():
    tree_str = general_converter(
        structured_converter, aux_obj_sentence, get_pos_nt, exclude_punct=True)
    assert tree_yield(tree_str) == generate_tokens(
        aux_obj_sentence, exclude_punct=True).split()


def test_structured_pos_keeps_da_and_surface_order_with_iobj():
    assert structured_converter(
        da_iobj_sentence, da_iobj_sentence[2], get_pos_nt).rstrip(
    ) == "(VERBP (PART да) (VERBP (NOUNP (PRON му)) (VERBP (VERB направи) (NOUNP (ADJ хубава) (NOUN прическа)))))"


def test_structured_pos_groups_aux_with_verb_when_obj_precedes_aux():
    assert structured_converter(
        wh_aux_sentence, wh_aux_sentence[3], get_pos_nt).rstrip(
    ) == "(VERBP (NOUNP (NOUN Баба)) (VERBP (VERBP (DET какво) (VERBP (AUX ще) (VERB направи))) (ADPP (ADP от) (NOUNP (NOUN гъбките)))))"


def test_structured_pos_builds_case_marked_predicate_before_copula():
    assert structured_converter(
        za_kogo_sentence, za_kogo_sentence[1], get_pos_nt).rstrip(
    ) == "(VERBP (VERBP (ADPP (ADP За) (NOUNP (PRON кого))) (AUX са)) (DET тези))"


def test_structured_pos_attaches_acl_as_sbar_inside_noun_phrase():
    assert structured_converter(
        acl_sentence, acl_sentence[0], get_pos_nt).rstrip(
    ) == "(NOUNP (NOUN време) (SBAR (VERBP (PART да) (VERB спи))))"


def test_structured_pos_attaches_relcl_as_sbar_inside_noun_phrase():
    assert structured_converter(
        relcl_sentence, relcl_sentence[0], get_pos_nt).rstrip(
    ) == "(NOUNP (NOUN книгата) (SBAR (VERBP (NOUNP (PRON която)) (VERB чета))))"


def test_structured_pos_maps_advcl_to_sbar():
    assert structured_converter(
        advcl_sentence, advcl_sentence[0], get_pos_nt).rstrip(
    ) == "(VERBP (VERB Пея) (SBAR (VERBP (SCONJ когато) (VERB идва))))"


def test_structured_pos_marks_matrix_questions_with_sq_and_wh_labels():
    assert general_converter(
        structured_converter, matrix_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (VERBP (VERBP (WHADVP (ADV Къде)) (VERBP (VERB има) (NOUNP (NOUN кремче)))) (PART бе)) (VOC (NOUN майче)))"


def test_structured_pos_extracts_root_k_word_in_copular_question():
    assert general_converter(
        structured_converter, copular_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHADVP (ADV Къде)) (VERBP (AUX е) (NOUNP (NOUN мимито))))"


def test_structured_pos_relabels_all_k_words_in_question():
    assert general_converter(
        structured_converter, multiple_wh_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHNP (PRON Кой)) (VERBP (WHNP (PRON кого)) (VERB видя)))"


def test_structured_pos_keeps_nonverbal_left_chunk_out_of_verbp():
    assert structured_converter(
        nonverbal_copular_split_sentence, nonverbal_copular_split_sentence[1],
        get_pos_nt
    ).rstrip() == "(VERBP (ADVP (CCONJ А) (ADV тука)) (VERBP (NOUNP (PRON кой)) (AUX е)))"


def test_structured_pos_attaches_negative_particle_before_peripheral_pp():
    assert structured_converter(
        negative_pp_sentence, negative_pp_sentence[4], get_pos_nt
    ).rstrip() == "(VERBP (ADPP (ADP На) (NOUNP (NOUN книжката))) (VERBP (PART не) (VERBP (NOUNP (PRON се)) (VERB рисува))))"


def test_structured_pos_attaches_negative_particle_before_aux_verb_chunk():
    assert structured_converter(
        negative_aux_sentence, negative_aux_sentence[2], get_pos_nt
    ).rstrip() == "(VERBP (PART Не) (VERBP (AUX е) (VERB счупено)))"


def test_structured_pos_builds_single_whnp_for_det_plus_noun_question():
    assert general_converter(
        structured_converter, wh_det_noun_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHNP (DET Кое) (NOUN момиченце)))"


def test_structured_pos_extracts_standalone_wh_object_before_verbp():
    assert general_converter(
        structured_converter, wh_object_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHNP (DET Какво)) (VERBP (VERB искаш)))"


def test_structured_pos_keeps_vocative_high_outside_root_whnp():
    assert general_converter(
        structured_converter, wh_vocative_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHNP (DET Какво)) (VOC (NOUN мамо)))"


def test_structured_pos_keeps_intj_high_outside_root_whnp():
    assert general_converter(
        structured_converter, wh_intj_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (WHNP (DET Какво)) (INTJ бе))"


def test_structured_pos_keeps_intj_and_voc_high_in_tez_koi_question():
    assert general_converter(
        structured_converter, tez_koi_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (VERBP (NOUNP (PRON Тез)) (VERBP (WHNP (PRON кои)) (AUX са))) (INTJ бе) (VOC (NOUN мамо)))"


def test_structured_pos_preserves_surface_order_for_li_object_question():
    tree_str = general_converter(
        structured_converter, li_object_question_sentence, get_pos_nt,
        exclude_punct=True)
    assert tree_yield(tree_str) == generate_tokens(
        li_object_question_sentence, exclude_punct=True).split()


def test_structured_pos_keeps_postverbal_object_inside_verbp_in_li_question():
    assert general_converter(
        structured_converter, li_object_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (VERBP (VERBP (VERB Искаш) (PART ли)) (NOUNP (NOUN книжката))))"


def test_structured_pos_keeps_root_case_wh_question_in_surface_order():
    assert general_converter(
        structured_converter, root_case_wh_question_sentence, get_pos_nt,
        exclude_punct=True
    ) == "(SQ (VOC (PROPN Саше)) (NOUNP (ADPP (ADP на) (WHQP (ADV колко))) (NOUNP (VERB си) (NOUN годинки))))"


def test_all_generated_parses_preserve_dependency_yield_without_punct():
    for sentence_under_test in PROJECTIVE_SENTENCES:
        expected_yield = generate_tokens(
            sentence_under_test, exclude_punct=True).split()
        for converter in CONVERTERS:
            for get_nt in LABELERS:
                tree_str = general_converter(
                    converter, sentence_under_test, get_nt, exclude_punct=True)
                assert tree_yield(tree_str) == expected_yield


def test_rootcross_included():
    assert not rootcross_included(sentence) and rootcross_included(nonproj_sentence)
