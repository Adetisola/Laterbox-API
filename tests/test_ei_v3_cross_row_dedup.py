"""Cross-row deduplication tests for EI v3 Homepage Composer."""

from ei.v3_composer import _build_non_personalized_composition
from ei.v3_models import CatalogRecordV3


def _make_record(idx: int, *, title: str = None, canonical: str = None) -> CatalogRecordV3:
    return CatalogRecordV3(
        mediaKey=f"movie:{idx}",
        canonicalId=canonical or f"canon:{idx}",
        titleId=str(idx),
        providerId="moviebox",
        title=title or f"Title {idx}",
        format="MOVIE",
        popularityScore=float(100 - idx),
        imdbRating=round(9.0 - idx * 0.05, 2),
        imdbRatingCount=2_000,
        releaseDate=f"2025-0{(idx % 9) + 1}-01",
    )


def test_non_personalized_composition_has_zero_cross_row_duplicates():
    records = [_make_record(i) for i in range(1, 36)]
    comp = _build_non_personalized_composition(
        "anon:dedup",
        records,
        excluded_keys=set(),
        consent_active=False,
    )
    assert len(comp.rails) == 3

    seen_keys = set()
    seen_canonicals = set()
    seen_titles = set()
    for rail in comp.rails:
        for item in rail.items:
            assert item.mediaKey not in seen_keys, f"Duplicate mediaKey across rails: {item.mediaKey}"
            assert item.canonicalId not in seen_canonicals, f"Duplicate canonicalId: {item.canonicalId}"
            nt = item.title.strip().lower()
            assert nt not in seen_titles, f"Duplicate title across rails: {item.title}"
            seen_keys.add(item.mediaKey)
            seen_canonicals.add(item.canonicalId)
            seen_titles.add(nt)

    assert comp.surpriseMe is not None
    assert comp.surpriseMe.mediaKey not in seen_keys
    assert comp.surpriseMe.canonicalId not in seen_canonicals
    assert comp.surpriseMe.title.strip().lower() not in seen_titles


def test_non_personalized_composition_dedupes_alias_titles_and_canonicals():
    # Two different mediaKeys sharing the same normalized title or canonicalId
    records = [
        _make_record(1, title="Dune: Part Two", canonical="canon:dune2"),
        _make_record(2, title="  dune:   part two ", canonical="canon:dune2_alt"),
        _make_record(3, title="Arrival", canonical="canon:dune2"),
        _make_record(4, title="Interstellar", canonical="canon:interstellar"),
    ]
    comp = _build_non_personalized_composition(
        "anon:alias",
        records,
        excluded_keys=set(),
        consent_active=False,
    )
    all_items = [it for rail in comp.rails for it in rail.items]
    if comp.surpriseMe is not None:
        all_items.append(comp.surpriseMe)
    # Only record 1 and record 4 are truly distinct (2 duplicates title, 3 duplicates canonicalId)
    assert [it.mediaKey for it in all_items] == ["movie:1", "movie:4"]
