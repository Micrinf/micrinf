//! Words for the ranking: Latin words (lower case, a plural `s` dropped) and numbers as they are, Korean (Hangul) as
//! character pairs of the word without its particle, Han and kana as character pairs. A query and a passage go through
//! the same function, so "보고서는" and "보고서" find each other and "tables" finds "table".

/// Korean particles and endings that follow a noun, longest first (a word keeps at least two letters of its stem).
const PARTICLES: &[&str] = &[
    "에서는",
    "으로는",
    "에게서",
    "으로서",
    "으로써",
    "에서",
    "에게",
    "한테",
    "까지",
    "부터",
    "처럼",
    "보다",
    "으로",
    "이다",
    "입니다",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "의",
    "에",
    "로",
    "와",
    "과",
    "도",
    "만",
    "랑",
];

fn is_hangul(c: char) -> bool {
    ('\u{ac00}'..='\u{d7a3}').contains(&c) || ('\u{3131}'..='\u{318e}').contains(&c)
}

/// Han ideographs and kana: no spaces between words, so pairs of characters stand for words.
fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
        || ('\u{3400}'..='\u{4dbf}').contains(&c)
        || ('\u{3040}'..='\u{30ff}').contains(&c)
}

fn pairs(chars: &[char], out: &mut Vec<String>) {
    match chars.len() {
        0 => {}
        1 => out.push(chars.iter().collect()),
        _ => out.extend(chars.windows(2).map(|w| w.iter().collect::<String>())),
    }
}

fn stem_korean(word: &[char]) -> &[char] {
    let s: String = word.iter().collect();
    for p in PARTICLES {
        if let Some(stem) = s.strip_suffix(p) {
            let n = stem.chars().count();
            if n >= 2 {
                return &word[..n];
            }
        }
    }
    word
}

fn latin(word: &str) -> String {
    let w = word.to_lowercase();
    // (a plural: "tables" -> "table", "taxes" -> "tax"; not "is", "gas", "class")
    if w.len() > 3 && w.chars().all(|c| c.is_ascii_alphabetic()) && !w.ends_with("ss") && !w.ends_with("us") {
        if let Some(s) =
            w.strip_suffix("es").filter(|s| s.ends_with(['x', 'z', 's']) || s.ends_with("ch") || s.ends_with("sh"))
        {
            return s.to_string();
        }
        if let Some(s) = w.strip_suffix('s') {
            return s.to_string();
        }
    }
    w
}

/// The terms of `text`, in order (a term may repeat).
pub fn terms(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_alphanumeric() && !is_hangul(c) && !is_cjk(c) {
            // a Latin word or a number; 3.5 and 1,200 stay whole
            let mut j = i;
            while j < chars.len() {
                let d = chars[j];
                let inner = (d == '.' || d == ',')
                    && j > i
                    && chars[j - 1].is_ascii_digit()
                    && chars.get(j + 1).is_some_and(|n| n.is_ascii_digit());
                if (d.is_alphanumeric() && !is_hangul(d) && !is_cjk(d)) || inner {
                    j += 1;
                } else {
                    break;
                }
            }
            let word: String = chars[i..j].iter().collect();
            out.push(if word.chars().any(|c| c.is_ascii_digit()) {
                word.replace(',', "").to_lowercase()
            } else {
                latin(&word)
            });
            i = j;
        } else if is_hangul(c) {
            let mut j = i;
            while j < chars.len() && is_hangul(chars[j]) {
                j += 1;
            }
            pairs(stem_korean(&chars[i..j]), &mut out);
            i = j;
        } else if is_cjk(c) {
            let mut j = i;
            while j < chars.len() && is_cjk(chars[j]) {
                j += 1;
            }
            pairs(&chars[i..j], &mut out);
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// About how many tokens `text` takes in the model's prompt: Latin text about 3.5 bytes a token, anything else one a
/// character (Korean is about that; it is meant to be on the safe side).
#[allow(dead_code)] // (the Documents list shows a document's size)
pub fn estimate_tokens(text: &str) -> usize {
    let (ascii, other) =
        text.chars().fold((0usize, 0usize), |(a, o), c| if c.is_ascii() { (a + 1, o) } else { (a, o + 1) });
    ascii * 2 / 7 + other + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn korean_particles_do_not_change_the_terms_of_a_noun() {
        assert_eq!(terms("보고서는"), terms("보고서"));
        assert_eq!(terms("보고서의"), terms("보고서"));
        assert_eq!(terms("서울에서"), terms("서울"));
        assert_eq!(terms("보고서"), ["보고", "고서"]);
        // a short word keeps its letters ("이" alone is not a particle of nothing)
        assert_eq!(terms("나는"), ["나는"]);
    }

    #[test]
    fn english_words_numbers_and_plurals() {
        assert_eq!(
            terms("The Tables of 2026, 1,200 users and 3.5 GB"),
            ["the", "table", "of", "2026", "1200", "user", "and", "3.5", "gb"]
        );
        assert_eq!(terms("class gas taxes boxes"), ["class", "gas", "tax", "box"]);
        assert_eq!(terms("Q3-2026"), ["q3", "2026"]);
    }

    #[test]
    fn han_and_mixed_text() {
        assert_eq!(terms("年度報告"), ["年度", "度報", "報告"]);
        assert_eq!(terms("GPU 메모리는 22GB"), ["gpu", "메모", "모리", "22gb"]);
        assert!(terms("  ... --- ").is_empty());
    }

    #[test]
    fn token_estimates_are_on_the_safe_side() {
        assert_eq!(estimate_tokens(""), 1);
        assert!(estimate_tokens(&"a".repeat(350)) >= 99);
        assert!(estimate_tokens(&"가".repeat(100)) >= 100);
    }
}
