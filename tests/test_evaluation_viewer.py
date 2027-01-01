import asyncio
import unittest
from unittest.mock import patch

from insufflation.evaluation_viewer import LatestScene, Selection


def selection(case="03", run="nw_tied", mode="refined", alignment="rigid"):
    return Selection(case, run, mode, alignment, ("skin",), True, True, True)


class LatestSceneTests(unittest.IsolatedAsyncioTestCase):
    async def test_discards_active_build_and_intermediate_requests(self):
        started = asyncio.Event()
        release = asyncio.Event()
        first = selection()
        last = selection("10", "sc_contact_A", "fallback", "identity")
        prepared, committed, statuses = [], [], []

        async def offload(_prepare, config, obsolete):
            prepared.append(config)
            if config == first:
                started.set()
                await release.wait()
                assert obsolete.is_set()
            return config, config, config

        worker = LatestScene(None, lambda config, data: committed.append((config, data)),
                             lambda *args: statuses.append(args), debounce=0)
        with patch("insufflation.evaluation_viewer.asyncio.to_thread", offload):
            worker.request(first)
            await asyncio.wait_for(started.wait(), 2)
            worker.request(selection("10", "sc_gravity", "fallback"))
            worker.request(selection("03", "sc_contact", "nninteractive", "identity"))
            worker.request(last)
            release.set()
            await asyncio.wait_for(worker.task, 2)
        self.assertEqual(prepared, [first, last])
        self.assertEqual(committed, [(last, (last, last, last))])
        self.assertEqual(statuses[-1], (last, None, None))
        self.assertEqual(worker.displayed, last)

    async def test_returning_to_displayed_state_discards_pending_build(self):
        prepared = []
        first, second = selection(), selection(alignment="identity")
        worker = LatestScene(lambda config, _: prepared.append(config),
                             lambda *_: None, lambda *_: None, debounce=0)
        async def offload(prepare, *args):
            return prepare(*args)

        with patch("insufflation.evaluation_viewer.asyncio.to_thread", offload):
            worker.request(first)
            await worker.task
            worker.request(second)
            worker.request(first)
            await worker.task
        self.assertEqual(prepared, [first])
        self.assertEqual(worker.displayed, first)
