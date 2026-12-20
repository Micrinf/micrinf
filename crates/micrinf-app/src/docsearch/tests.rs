use super::*;

fn doc(id: &str, name: &str, pages: &[&str]) -> Doc {
    Doc {
        id: id.into(),
        name: name.into(),
        pages: pages.iter().map(|s| s.to_string()).collect(),
        paged: true,
        pictures: vec![],
    }
}

fn sample() -> Index {
    Index::new(vec![
        doc(
            "aaaaaaaaaaaa",
            "report.pdf",
            &[
                "# Quarterly report\n\nRevenue grew in the third quarter, driven by the laptop line.",
                "## Costs\n\nThe cost of cloud hosting was 1,200 dollars per month.\n\n| Region | Users |\n| --- | --- |\n| Seoul | 4800 |\n| Busan | 910 |",
            ],
        ),
        doc(
            "bbbbbbbbbbbb",
            "보고서.pdf",
            &["# 분기 보고서\n\n이번 분기 매출은 노트북 제품군이 이끌었습니다.", "## 비용\n\n클라우드 호스팅 비용은 한 달에 120만 원이었습니다."],
        ),
    ])
}

#[test]
fn english_numbers_and_tables_are_found_with_their_place() {
    let ix = sample();
    let h = ix.search("cloud hosting cost", &[], 3);
    assert_eq!((h[0].doc.as_str(), h[0].page), ("aaaaaaaaaaaa", Some(2)));
    assert_eq!(h[0].heading, "Costs");
    assert!(h[0].snippet.contains("1,200 dollars"));
    // a table cell: the row comes with the header row
    let t = ix.search("Busan users", &[], 1);
    assert_eq!(t[0].page, Some(2));
    assert_eq!(t[0].snippet, "| Region | Users |\n| Busan | 910 |");
    // a number
    assert_eq!(ix.search("4800", &[], 1)[0].doc, "aaaaaaaaaaaa");
}

#[test]
fn korean_with_particles_finds_its_passage() {
    let ix = sample();
    let h = ix.search("클라우드 호스팅 비용은 얼마였나요", &[], 2);
    assert_eq!((h[0].doc.as_str(), h[0].page), ("bbbbbbbbbbbb", Some(2)));
    assert!(ix.search("노트북의 매출", &[], 1)[0].snippet.contains("노트북"));
}

#[test]
fn the_scope_limits_the_search_and_an_empty_result_is_empty() {
    let ix = sample();
    let only = ix.search("cost", &["bbbbbbbbbbbb"], 5);
    assert!(only.iter().all(|h| h.doc == "bbbbbbbbbbbb"));
    assert!(ix.search("zebra quantum", &[], 5).is_empty());
    assert!(ix.search("", &[], 5).is_empty());
    assert!(ix.search("???", &[], 5).is_empty());
    assert!(Index::new(vec![]).search("cost", &[], 5).is_empty());
    assert!(ix.search("cost", &["cccccccccccc"], 5).is_empty());
}

#[test]
fn a_markdown_file_has_sections_but_no_pages() {
    let md = Doc {
        id: "cccccccccccc".into(),
        name: "notes.md".into(),
        pages: vec!["# Plan\n\nship on Friday\n\n## Risks\n\nthe disk is full".into()],
        paged: false,
        pictures: vec![],
    };
    let ix = Index::new(vec![md]);
    let h = ix.search("disk full", &[], 1);
    assert_eq!((h[0].page, h[0].heading.as_str()), (None, "Risks"));
}
