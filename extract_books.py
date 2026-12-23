"""
Phase 4 and 6 prep: pull title, description and genres for our subset books.
Inputs: data/goodreads_books.json.gz, data/goodreads_book_genres_initial.json.gz
Output: data/books_subset.json
"""

import gzip
import json

SUBSET = "data/subset_reviews.jsonl"
BOOKS = "data/goodreads_books.json.gz"
GENRES = "data/goodreads_book_genres_initial.json.gz"
OUT = "data/books_subset.json"


def main():
    wanted = set()
    with open(SUBSET, encoding="utf-8") as f:
        for line in f:
            wanted.add(json.loads(line)["book_id"])
    print(f"Subset books: {len(wanted)}")

    books = {}
    with gzip.open(BOOKS, "rt", encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if b["book_id"] in wanted:
                books[b["book_id"]] = {"title": b.get("title", ""),
                                       "description": b.get("description", ""), "genres": {}}
    print(f"Found metadata for {len(books)} books")

    with gzip.open(GENRES, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["book_id"] in books:
                books[g["book_id"]]["genres"] = g.get("genres", {})

    with_desc = sum(1 for b in books.values() if b["description"].strip())
    with_genre = sum(1 for b in books.values() if b["genres"])
    lengths = sorted(len(b["description"].split()) for b in books.values())
    print(f"With description: {with_desc}/{len(wanted)}; with genres: {with_genre}/{len(wanted)}")
    print(f"Description words: median {lengths[len(lengths) // 2]}, "
          f"90th percentile {lengths[int(len(lengths) * 0.9)]}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(books, f, ensure_ascii=False)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
