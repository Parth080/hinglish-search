"""The tools people use to write and judge the human test set.

The order of work is fixed in ``hinglish_search.testset``: write, freeze queries,
pool, judge, freeze judgments. Each step here refuses to run out of order.

* ``store``: the files of one test set, and the only code that changes them.
* ``topics``, ``writing``, ``importer``: write mode. None of them reads the corpus.
* ``pool``: gathers documents to judge, once the queries are frozen.
* ``judging``, ``agreement``: judge mode and the second judge.
* ``coverage``: progress against the targets.
* ``app``, ``cli``: the local web app and the commands around it.
"""
