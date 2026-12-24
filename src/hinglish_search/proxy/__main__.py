"""Build every proxy set and the style reference, then print the counts."""

from __future__ import annotations

import json

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.proxy import dakshina_eval, hinglish_top, patle, style
from hinglish_search.proxy.common import HTTP_CACHE_DIR


def main() -> None:
    with PoliteClient(cache_dir=HTTP_CACHE_DIR) as client:
        report = {
            hinglish_top.SOURCE_ID: hinglish_top.build(client),
            patle.SOURCE_ID: patle.build(client),
            "style": style.build(client),
        }
    with dakshina_eval.range_client() as client:
        report[dakshina_eval.RESPELLED_SET] = dakshina_eval.build(client)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
