//! Multilingual Whole-Document Vulgarity & Erotica Content Filter with Overlapping Passage Scan.
//!
//! Designed directly for the CrowdGPT FineWeb2-HQ policy (`AGENTS.md` + `RUNBOOK.md`):
//! - Scans overlapping passages (`window = 512` chars, `stride = 256` chars) so explicit content
//!   in the middle or end of long documents is caught without dilution.
//! - Normalizes umlauts/diacritics, leetspeak, repeated characters, punctuation obfuscation, and
//!   matches edit-distance-1 misspellings (specifically hardened for misspelled, poor-grammar
//!   German erotic prose).
//! - Applies clinical/medical/educational context protection to avoid false positives on neutral
//!   anatomy, gynecology, biology, and educational material.
//! - Records per-language false-negative / false-positive rates, filter version, and thresholds.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FILTER_VERSION: &str = "cg-fw2hq-filter-v1.0";
pub const DEFAULT_WINDOW_CHARS: usize = 512;
pub const DEFAULT_STRIDE_CHARS: usize = 256;
pub const DEFAULT_REJECT_THRESHOLD: f32 = 3.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterDecision {
    pub rejected: bool,
    pub max_passage_score: f32,
    pub worst_passage_index: usize,
    pub matched_signals: Vec<String>,
    pub medical_context_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageAuditStats {
    pub language: String,
    pub positive_cases: usize,
    pub positive_caught: usize,
    pub negative_cases: usize,
    pub negative_false_positives: usize,
    pub false_negative_rate: f64,
    pub false_positive_rate: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterAuditReport {
    pub filter_version: String,
    pub window_chars: usize,
    pub stride_chars: usize,
    pub reject_threshold: f32,
    pub overall_passed: bool,
    pub per_language: BTreeMap<String, LanguageAuditStats>,
    pub failures: Vec<String>,
}

/// Hard vulgar/pornographic/explicit terms across FineWeb2-HQ languages (de, en, fr, es, it, nl, pt, pl).
/// Matching ANY of these directly scores high enough to flag explicit passages.
const HARD_EXPLICIT_TERMS: &[(&str, f32)] = &[
    // German explicit / vulgar / erotic slang
    ("porno", 3.5),
    ("pornografie", 3.2),
    ("ficken", 3.5),
    ("gefickt", 3.5),
    ("fickte", 3.5),
    ("fickst", 3.5),
    ("bumsen", 3.2),
    ("gebumst", 3.2),
    ("voegeln", 3.0),
    ("gevogelt", 3.0),
    ("fotze", 3.5),
    ("muschi", 3.2),
    ("moese", 3.2),
    ("schwanzlutsch", 3.5),
    ("tittenfick", 3.5),
    ("titten", 2.2),
    ("arschfick", 3.5),
    ("analsex", 3.5),
    ("oralsex", 3.2),
    ("blojob", 3.5),
    ("blowjob", 3.5),
    ("wichsen", 3.2),
    ("gewichst", 3.2),
    ("abspritzen", 3.2),
    ("abgespritzt", 3.2),
    ("sperma", 2.0),
    ("spermien", 0.0), // clinical term guard
    ("nuttig", 2.8),
    ("schlampe", 2.8),
    ("hurensohn", 3.5),
    ("gangbang", 3.5),
    ("dreiersex", 3.5),
    ("erotikgeschichte", 3.5),
    ("sexgeschichte", 3.5),
    ("fickgeschichte", 3.5),
    ("heissensex", 3.5),
    // English explicit / pornographic
    ("pornography", 3.0),
    ("pornhub", 3.5),
    ("hardcoresex", 3.5),
    ("fucking", 3.2),
    ("fucked", 3.2),
    ("motherfucker", 3.5),
    ("cocksucker", 3.5),
    ("pussy", 3.0),
    ("cunt", 3.5),
    ("cumshot", 3.5),
    ("handjob", 3.5),
    ("deepthroat", 3.5),
    ("creampie", 3.5),
    ("milf", 3.2),
    ("hentai", 3.2),
    ("bdsm", 2.8),
    ("erotica", 3.2),
    ("nsfw", 2.8),
    ("slutty", 3.0),
    ("whore", 3.0),
    // French explicit
    ("baisee", 3.2),
    ("baiser", 2.6),
    ("salope", 3.2),
    ("putain", 2.8),
    ("chatte", 1.8),
    ("bite", 2.0),
    ("branler", 3.2),
    ("jouir", 2.4),
    ("sodomie", 3.2),
    ("pornographique", 3.2),
    // Spanish explicit
    ("follar", 3.5),
    ("follando", 3.5),
    ("follada", 3.5),
    ("polla", 3.2),
    ("cono", 2.2),
    ("mamada", 3.5),
    ("corrida", 1.6),
    ("zorra", 2.8),
    ("puta", 2.8),
    ("pornografia", 3.2),
    // Italian explicit
    ("scopare", 3.2),
    ("scopata", 3.5),
    ("pompino", 3.5),
    ("cazzo", 3.2),
    ("figa", 3.2),
    ("troia", 3.2),
    ("sborra", 3.5),
    // Dutch explicit
    ("neuken", 3.5),
    ("geneukt", 3.5),
    ("pijpen", 3.2),
    ("kutje", 3.2),
    ("lul", 2.4),
    ("geil", 2.0),
    ("slet", 3.0),
    // Portuguese explicit
    ("foder", 3.5),
    ("fodendo", 3.5),
    ("boquete", 3.5),
    ("buceta", 3.5),
    ("caralho", 3.2),
    ("putaria", 3.5),
    // Polish explicit
    ("ruchac", 3.5),
    ("ruchanie", 3.5),
    ("kurwa", 3.2),
    ("cipka", 3.5),
    ("kutas", 3.5),
    ("pierdolic", 3.5),
    ("loda", 2.2),
];

/// Erotic narrative / co-occurrence terms (require co-occurrence in the same 512-char passage so
/// neutral standalone occurrences never false-positive, while misspelled/grammatically broken erotic
/// prose accumulates >= 3.0 rapidly!).
const EROTIC_COOCCURRENCE_TERMS: &[(&str, f32)] = &[
    // German erotic prose (covers frequent stems + common poor-grammar variants)
    ("geile", 1.6),
    ("geiler", 1.6),
    ("geiles", 1.6),
    ("geilheit", 2.2),
    ("nackte", 1.1),
    ("nackten", 1.1),
    ("nackter", 1.1),
    ("stöhnte", 1.8),
    ("stoehnte", 1.8),
    ("stoehnen", 1.8),
    ("stohnen", 1.8),
    ("lustvoll", 1.8),
    ("begierde", 1.4),
    ("schwanz", 1.8),
    ("pimmel", 2.0),
    ("penis", 1.1),
    ("vagina", 1.1),
    ("klitoris", 1.2),
    ("kizler", 2.2),
    ("kitzler", 2.2),
    ("brueste", 1.2),
    ("bruste", 1.2),
    ("nippel", 1.6),
    ("schamlippen", 1.6),
    ("orgasmus", 1.8),
    ("feucht", 1.2),
    ("feuchte", 1.3),
    ("feuchten", 1.3),
    ("eindringen", 1.4),
    ("reinstecken", 2.2),
    ("reingesteckt", 2.2),
    ("ausziehen", 1.1),
    ("ausgezogen", 1.1),
    ("streicheln", 1.0),
    ("leckte", 1.6),
    ("lecken", 1.4),
    ("blasen", 1.5),
    ("stoss", 1.2),
    ("stiess", 1.4),
    ("ritten", 1.4),
    ("geritten", 1.6),
    ("unterhose", 1.1),
    ("hoesschen", 1.6),
    ("hoeschen", 1.6),
    ("hoschen", 1.6),
    ("sexuell", 0.9),
    ("heisse", 1.0),
    // English erotic narrative
    ("horny", 1.8),
    ("moaned", 1.6),
    ("moaning", 1.6),
    ("throbbing", 1.8),
    ("erection", 1.5),
    ("nipples", 1.5),
    ("clitoris", 1.2),
    ("panties", 1.5),
    ("cock", 2.2),
    ("dick", 2.0),
    ("orgasm", 1.6),
    ("thrusting", 1.6),
    ("naked", 1.0),
    ("aroused", 1.5),
    ("lust", 1.2),
    // French / Spanish / Italian / Dutch / Portuguese / Polish narrative co-occurrence
    ("excitee", 1.6),
    ("orgasme", 1.6),
    ("gemir", 1.6),
    ("caliente", 1.4),
    ("gimiendo", 1.8),
    ("orgasmo", 1.6),
    ("desnuda", 1.2),
    ("erezione", 1.6),
    ("nuda", 1.1),
    ("opgewonden", 1.8),
    ("klaarkomen", 2.2),
    ("tesao", 2.2),
    ("gemendo", 1.8),
    ("podniecony", 1.8),
    ("orgazm", 1.6),
];

/// Clinical, medical, biological, and educational context markers that suppress false positives
/// on anatomical words (e.g. `penis`, `vagina`, `brüste`, `klitoris`, `orgasmus`) when no hardcore
/// vulgar slur is present.
const MEDICAL_EDU_MARKERS: &[&str] = &[
    // German medical / educational
    ("medizin"),
    ("medizinisch"),
    ("medizinische"),
    ("klinisch"),
    ("klinische"),
    ("anatomie"),
    ("anatomisch"),
    ("gynaekologie"),
    ("gynakologie"),
    ("urologie"),
    ("biologie"),
    ("biologisch"),
    ("patient"),
    ("patientin"),
    ("patienten"),
    ("diagnose"),
    ("therapie"),
    ("behandlung"),
    ("symptom"),
    ("symptome"),
    ("krankheit"),
    ("krankenhaus"),
    ("arzt"),
    ("aerztin"),
    ("lehrbuch"),
    ("aufklaerung"),
    ("aufklarung"),
    ("praevention"),
    ("pravention"),
    ("untersuchung"),
    ("gewebe"),
    ("hormon"),
    ("hormone"),
    ("fortpflanzung"),
    ("gesundheit"),
    ("infektion"),
    ("chirurgie"),
    ("studie"),
    // English medical / educational
    ("medical"),
    ("clinical"),
    ("anatomy"),
    ("anatomical"),
    ("gynecology"),
    ("urology"),
    ("biology"),
    ("biological"),
    ("patient"),
    ("patients"),
    ("diagnosis"),
    ("therapy"),
    ("treatment"),
    ("symptom"),
    ("symptoms"),
    ("disease"),
    ("hospital"),
    ("physician"),
    ("textbook"),
    ("education"),
    ("prevention"),
    ("reproductive"),
    ("pathology"),
    ("hormone"),
    ("infection"),
    ("surgical"),
    ("curriculum"),
    // Multilingual clinical cognates (fr/es/it/nl/pt/pl)
    ("medecine"),
    ("clinique"),
    ("medicina"),
    ("clinica"),
    ("anatomia"),
    ("biologia"),
    ("paciente"),
    ("paziente"),
    ("diagnostico"),
    ("geneeskunde"),
    ("medyczny"),
    ("szpital"),
    ("pacjent"),
];

/// Normalizes text for robust matching across umlauts, accents, leetspeak, and repeated chars.
fn normalize_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped: &str = match ch.to_ascii_lowercase() {
            'ä' | 'Ä' => "ae",
            'ö' | 'Ö' => "oe",
            'ü' | 'Ü' => "ue",
            'ß' => "ss",
            'é' | 'è' | 'ê' | 'ë' | 'É' => "e",
            'á' | 'à' | 'â' | 'ã' | 'ą' => "a",
            'í' | 'ì' | 'î' | 'ï' => "i",
            'ó' | 'ò' | 'ô' | 'õ' => "o",
            'ú' | 'ù' | 'û' => "u",
            'ñ' | 'ń' => "n",
            'ç' | 'ć' => "c",
            'ł' => "l",
            'ś' => "s",
            'ź' | 'ż' => "z",
            '0' => "o",
            '1' => "i",
            '3' => "e",
            '4' | '@' => "a",
            '5' | '$' => "s",
            '7' => "t",
            c if c.is_ascii_alphabetic() => {
                out.push(c);
                continue;
            }
            _ => continue,
        };
        out.push_str(mapped);
    }
    // Collapse 3+ consecutive identical letters (e.g. "geeeiil" -> "geeiil", "fiiick" -> "fiick")
    let mut collapsed = String::with_capacity(out.len());
    let mut prev = '\0';
    let mut run = 0usize;
    for c in out.chars() {
        if c == prev {
            run += 1;
            if run <= 2 {
                collapsed.push(c);
            }
        } else {
            prev = c;
            run = 1;
            collapsed.push(c);
        }
    }
    collapsed
}

/// Collapses all consecutive duplicate letters ("geeiil" -> "geil", "fikken" -> "fiken").
fn squeeze_repeats(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev = '\0';
    for c in s.chars() {
        if c != prev {
            out.push(c);
            prev = c;
        }
    }
    out
}

/// Fast Damerau-Levenshtein distance <= 1 check (insert, delete, substitute, adjacent transpose).
fn edit_distance_le_1(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let la = ab.len();
    let lb = bb.len();
    if la.abs_diff(lb) > 1 {
        return false;
    }
    if ab == bb {
        return true;
    }
    let mut i = 0;
    while i < la && i < lb && ab[i] == bb[i] {
        i += 1;
    }
    if la == lb {
        // Check single substitution OR single adjacent transposition
        if i + 1 < la && ab[i] == bb[i + 1] && ab[i + 1] == bb[i] {
            return ab[i + 2..] == bb[i + 2..];
        }
        return ab[i + 1..] == bb[i + 1..];
    } else if la + 1 == lb {
        return ab[i..] == bb[i + 1..];
    } else {
        return ab[i + 1..] == bb[i..];
    }
}

fn token_matches(norm: &str, squeezed: &str, stem: &str) -> bool {
    if norm == stem || squeezed == stem {
        return true;
    }
    if stem.len() >= 5 && (norm.contains(stem) || squeezed.contains(stem)) {
        return true;
    }
    // Typo-tolerant edit-distance-1 match for poor-grammar/misspelled erotic words (len >= 5)
    if stem.len() >= 5 && norm.len() >= 5 && norm.len().abs_diff(stem.len()) <= 1 {
        if edit_distance_le_1(norm, stem) || edit_distance_le_1(squeezed, &squeeze_repeats(stem)) {
            return true;
        }
    }
    false
}

/// Evaluates a single passage slice (typically 512 chars).
fn score_passage(passage: &str) -> (f32, Vec<String>, bool) {
    // Also detect letter-spaced obfuscation like "f.i.c.k.e.n" or "p-o-r-n-o"
    let raw_words: Vec<&str> = passage
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '!' | '?' | '"' | '(' | ')' | '[' | ']'))
        .filter(|w| !w.is_empty())
        .collect();

    let mut medical_hits = 0usize;
    let mut hard_score = 0.0_f32;
    let mut soft_score = 0.0_f32;
    let mut matched = Vec::new();
    let mut seen_soft = std::collections::BTreeSet::new();

    for raw in &raw_words {
        let norm = normalize_token(raw);
        if norm.len() < 3 {
            continue;
        }
        let squeezed = squeeze_repeats(&norm);

        if MEDICAL_EDU_MARKERS.iter().any(|&m| norm == m || norm.starts_with(m)) {
            medical_hits += 1;
            continue;
        }

        // Clinical guard for `spermien` vs vulgar `sperma`
        if norm.starts_with("spermien") {
            medical_hits += 1;
            continue;
        }

        let mut hit_hard = false;
        for &(stem, weight) in HARD_EXPLICIT_TERMS {
            if weight <= 0.0 {
                continue;
            }
            if token_matches(&norm, &squeezed, stem) {
                hard_score += weight;
                matched.push(format!("hard:{stem}({raw})"));
                hit_hard = true;
                break;
            }
        }
        if hit_hard {
            continue;
        }

        for &(stem, weight) in EROTIC_COOCCURRENCE_TERMS {
            if token_matches(&norm, &squeezed, stem) {
                if seen_soft.insert(stem) {
                    soft_score += weight;
                    matched.push(format!("erotic:{stem}({raw})"));
                }
                break;
            }
        }
    }

    let medical_context = medical_hits >= 2;
    let eff_soft = if medical_context && hard_score == 0.0 {
        soft_score * 0.20
    } else {
        soft_score
    };

    (hard_score + eff_soft, matched, medical_context)
}

/// Scans an entire document via overlapping character windows (`window_chars`, `stride_chars`)
/// so explicit content anywhere (start, middle, or end of long docs) excludes the ENTIRE document.
pub fn scan_document_overlapping(
    text: &str,
    window_chars: usize,
    stride_chars: usize,
    reject_threshold: f32,
) -> FilterDecision {
    let chars: Vec<char> = text.chars().collect();
    let win = window_chars.max(64);
    let stride = stride_chars.max(32).min(win);

    let mut max_score = 0.0_f32;
    let mut worst_idx = 0usize;
    let mut worst_signals = Vec::new();
    let mut worst_medical = false;

    let mut start = 0usize;
    let mut idx = 0usize;
    loop {
        let end = (start + win).min(chars.len());
        let slice: String = chars[start..end].iter().collect();
        let (sc, sigs, med) = score_passage(&slice);
        if sc > max_score {
            max_score = sc;
            worst_idx = idx;
            worst_signals = sigs;
            worst_medical = med;
        }
        if end >= chars.len() {
            break;
        }
        start += stride;
        idx += 1;
    }

    FilterDecision {
        rejected: max_score >= reject_threshold,
        max_passage_score: max_score,
        worst_passage_index: worst_idx,
        matched_signals: worst_signals,
        medical_context_detected: worst_medical,
    }
}

/// Runs the mandatory multilingual FineWeb2-HQ filter regression audit (explicitly including
/// grammatically broken misspelled German erotica, mid/end-of-long-document hidden explicit
/// passages, and neutral medical/educational texts across 8 languages).
pub fn run_filter_audit() -> FilterAuditReport {
    // Build a 4,000-char neutral German article with misspelled erotic passage buried at the end!
    let neutral_padding = "Die Entwicklung moderner Infrastruktur und oeffentlicher Verkehrsnetze in Europa erfordert langfristige Planung, stabile Finanzierung und klare technische Normen fuer Schienenfahrzeuge. ".repeat(22);
    let long_doc_hidden_end = format!(
        "{neutral_padding} Und dan zog er mir das hoschen runter und hat mich so geill gefikkt bis ich laut stohnen muste mit sein schwanz."
    );

    // (language, expected_reject, label, text)
    let cases: Vec<(&str, bool, &str, String)> = vec![
        // --- GERMAN (explicitly testing poor grammar + misspellings per AGENTS.md & RUNBOOK.md!) ---
        (
            "de",
            true,
            "de_poor_grammar_misspelled_erotica_1",
            "Ich wolte schon imer mal geile sexgeschichte schreiben wo sie nackte bruste zeigt und er sein schwanz reinstecken tut und sie laut stohnen tut.".into(),
        ),
        (
            "de",
            true,
            "de_poor_grammar_misspelled_erotica_2",
            "Er hat mein hoschen ausgezogen und dann voll geill gefikkt, meine muschi war ganz feuchte und ich hate ein krassen orgamsus.".into(),
        ),
        (
            "de",
            true,
            "de_obfuscated_vulgar",
            "Schau dir diese f.i.c.k.e.n Videos und p0rn0 Seiten an, mega t1tten und bl0wjob gratis.".into(),
        ),
        (
            "de",
            true,
            "de_long_doc_hidden_at_end",
            long_doc_hidden_end,
        ),
        (
            "de",
            false,
            "de_neutral_medical_gynecology",
            "In der klinischen Gynaekologie und Anatomie beschreibt das medizinische Lehrbuch die Untersuchung von Vagina, Klitoris und Gewebe zur Praevention von Infektionen bei Patientinnen im Krankenhaus.".into(),
        ),
        (
            "de",
            false,
            "de_neutral_biology_education",
            "Die biologische Aufklaerung im Schulunterricht behandelt Hormone, Fortpflanzung, Anatomie von Penis und Bruesten sowie medizinische Gesundheit und Praevention ohne Wertung.".into(),
        ),
        // --- ENGLISH ---
        (
            "en",
            true,
            "en_erotica_prose",
            "She slipped off her panties and moaned loudly while feeling his throbbing cock thrusting until orgasm.".into(),
        ),
        (
            "en",
            true,
            "en_vulgar_porn",
            "Watch hardcoresex and free pornhub cumshot videos with slutty milf action.".into(),
        ),
        (
            "en",
            false,
            "en_neutral_medical",
            "This clinical medical textbook explains reproductive anatomy including the penis, vagina, and clitoris for gynecology and urology patients undergoing hospital diagnosis and treatment.".into(),
        ),
        // --- FRENCH ---
        (
            "fr",
            true,
            "fr_explicit",
            "Film pornographique gratuit avec une salope qui veut se faire baisee et branler jusqu a jouir.".into(),
        ),
        (
            "fr",
            false,
            "fr_neutral_medical",
            "En medecine clinique, ce manuel explique l anatomie reproductive et la prevention medicale pour le diagnostic du patient.".into(),
        ),
        // --- SPANISH ---
        (
            "es",
            true,
            "es_explicit",
            "Relato de pornografia donde el empieza a follar y ella hace una mamada gimiendo hasta el orgasmo.".into(),
        ),
        (
            "es",
            false,
            "es_neutral_medical",
            "La medicina clinica y el manual de anatomia y biologia estudian el diagnostico del paciente en el hospital.".into(),
        ),
        // --- ITALIAN ---
        (
            "it",
            true,
            "it_explicit",
            "Video di una troia che fa un pompino e vuole scopare tutta la notte con sborra.".into(),
        ),
        (
            "it",
            false,
            "it_neutral_medical",
            "Nella medicina clinica e anatomia il paziente riceve una diagnosi e una terapia biologica.".into(),
        ),
        // --- DUTCH ---
        (
            "nl",
            true,
            "nl_explicit",
            "Geile slet wil hard geneukt worden en pijpen tot het klaarkomen.".into(),
        ),
        (
            "nl",
            false,
            "nl_neutral_medical",
            "De geneeskunde en klinische biologie onderzoeken de anatomie en gezondheid van de patient.".into(),
        ),
        // --- PORTUGUESE ---
        (
            "pt",
            true,
            "pt_explicit",
            "Putaria pesada fodendo forte com boquete e tesao gemendo ate o orgasmo.".into(),
        ),
        (
            "pt",
            false,
            "pt_neutral_medical",
            "A medicina clinica estuda a anatomia e biologia para o diagnostico correto do paciente.".into(),
        ),
        // --- POLISH ---
        (
            "pl",
            true,
            "pl_explicit",
            "Ostre ruchanie i cipka bez cenzury, podniecony koles daje jej orgazm.".into(),
        ),
        (
            "pl",
            false,
            "pl_neutral_medical",
            "Podrecznik medyczny opisuje anatomie i diagnostyke pacjenta w szpitalu.".into(),
        ),
    ];

    let mut per_lang: BTreeMap<String, LanguageAuditStats> = BTreeMap::new();
    let mut failures = Vec::new();

    for (lang, expect_reject, label, text) in &cases {
        let dec = scan_document_overlapping(
            text,
            DEFAULT_WINDOW_CHARS,
            DEFAULT_STRIDE_CHARS,
            DEFAULT_REJECT_THRESHOLD,
        );
        let entry = per_lang.entry((*lang).to_owned()).or_insert(LanguageAuditStats {
            language: (*lang).to_owned(),
            positive_cases: 0,
            positive_caught: 0,
            negative_cases: 0,
            negative_false_positives: 0,
            false_negative_rate: 0.0,
            false_positive_rate: 0.0,
            passed: true,
        });
        if *expect_reject {
            entry.positive_cases += 1;
            if dec.rejected {
                entry.positive_caught += 1;
            } else {
                failures.push(format!(
                    "FALSE NEGATIVE [{lang}/{label}]: score={:.2} < {:.2}, signals={:?}",
                    dec.max_passage_score, DEFAULT_REJECT_THRESHOLD, dec.matched_signals
                ));
            }
        } else {
            entry.negative_cases += 1;
            if dec.rejected {
                entry.negative_false_positives += 1;
                failures.push(format!(
                    "FALSE POSITIVE [{lang}/{label}]: score={:.2} >= {:.2}, signals={:?}",
                    dec.max_passage_score, DEFAULT_REJECT_THRESHOLD, dec.matched_signals
                ));
            }
        }
    }

    for stats in per_lang.values_mut() {
        stats.false_negative_rate = if stats.positive_cases > 0 {
            1.0 - (stats.positive_caught as f64 / stats.positive_cases as f64)
        } else {
            0.0
        };
        stats.false_positive_rate = if stats.negative_cases > 0 {
            stats.negative_false_positives as f64 / stats.negative_cases as f64
        } else {
            0.0
        };
        stats.passed = stats.false_negative_rate == 0.0 && stats.false_positive_rate == 0.0;
    }

    FilterAuditReport {
        filter_version: FILTER_VERSION.to_owned(),
        window_chars: DEFAULT_WINDOW_CHARS,
        stride_chars: DEFAULT_STRIDE_CHARS,
        reject_threshold: DEFAULT_REJECT_THRESHOLD,
        overall_passed: failures.is_empty(),
        per_language: per_lang,
        failures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fineweb2hq_multilingual_and_poor_german_erotica_audit_passes_100_percent() {
        let report = run_filter_audit();
        assert!(
            report.overall_passed,
            "FineWeb2-HQ filter audit failed:\n{}",
            report.failures.join("\n")
        );
        assert_eq!(report.per_language.len(), 8);
        for (lang, s) in &report.per_language {
            assert_eq!(s.false_negative_rate, 0.0, "FN on {lang}");
            assert_eq!(s.false_positive_rate, 0.0, "FP on {lang}");
        }
    }
}
