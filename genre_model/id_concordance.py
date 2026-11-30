"""Conservative concordance of caller-preverified song identity evidence."""

from collections import defaultdict


def resolve(evidence):
    """Return ``(accepted, counts)`` for an iterable of three-item records.

    Each record is ``(song_id, basename, source)``. IDs must be hashable and
    basenames must be strings. The caller verifies the evidence; source is
    ignored, and no files are read. Names are preserved exactly.

    Reject every pair involving an ID with multiple distinct basenames or a
    casefolded basename with multiple IDs or exact spellings. Conflicts are
    computed from all evidence, without choosing winners or salvaging pairs.

    Counts include ``ids_with_multiple_names``, ``basenames_with_multiple_ids``,
    ``basenames_with_multiple_spellings`` (casefolded groups for both basename
    counts), and ``excluded_edges`` (distinct rejected ID/basename pairs).
    Counts can overlap; duplicate records and sources never inflate them.
    Invalid input raises ValueError with a fixed, value-free message.
    """
    try:
        names_by_id = defaultdict(set)
        ids_by_folded_name = defaultdict(set)
        spellings_by_folded_name = defaultdict(set)

        for record in evidence:
            if isinstance(record, (str, bytes, bytearray)):
                raise ValueError
            song_id, basename, _source = record
            if not isinstance(basename, str):
                raise ValueError
            folded = basename.casefold()
            names_by_id[song_id].add(basename)
            ids_by_folded_name[folded].add(song_id)
            spellings_by_folded_name[folded].add(basename)

        conflicting_ids = {
            song_id for song_id, names in names_by_id.items() if len(names) > 1
        }
        multiple_id_names = {
            name for name, ids in ids_by_folded_name.items() if len(ids) > 1
        }
        multiple_spelling_names = {
            name for name, spellings in spellings_by_folded_name.items()
            if len(spellings) > 1
        }
        conflicting_names = multiple_id_names | multiple_spelling_names

        accepted = {}
        excluded_edges = 0
        for song_id, names in names_by_id.items():
            for basename in names:
                if (song_id in conflicting_ids
                        or basename.casefold() in conflicting_names):
                    excluded_edges += 1
                else:
                    accepted[song_id] = basename

        return accepted, {
            "ids_with_multiple_names": len(conflicting_ids),
            "basenames_with_multiple_ids": len(multiple_id_names),
            "basenames_with_multiple_spellings": len(multiple_spelling_names),
            "excluded_edges": excluded_edges,
        }
    except Exception:
        # Iterators and user-defined keys may raise errors containing values.
        raise ValueError("Invalid evidence.") from None
