"""End-to-end stop-routing coverage for the count skill.

A MiniCroft loads the real skill plugin, so these tests exercise the same
pipeline dispatch used at runtime: the stop pipeline (global vs targeted stop)
and the padatious pipeline (the ``count_to_N`` intent that can run forever).

Assertions are drift-immune on purpose. Rather than pinning an ordered,
counted ``expected_messages`` list, each test asserts the *presence* of the
deterministic routing anchors for its scenario (a ``{skill_id}:<Intent>`` match
and/or the stop skeleton) plus the relevant side effect. This survives three
message-bus behaviours that would otherwise make a positional list flaky:

* the ``ovos.*`` bus-namespace dual-send doubles some topics, so a counted
  assertion sees "too many" messages;
* the intent-failure terminal is spelled ``complete_intent_failure`` on older
  cores and ``ovos.intent.unmatched`` on newer ones;
* the per-pipeline ``*.stop.response`` fan-out arrives in a non-deterministic
  order and its membership varies with the installed plugins.
"""
import time
from unittest import TestCase

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_utils import create_daemon
from ovos_utils.log import LOG

from ovoscope import CaptureSession, get_minicroft

SKILL_ID = "ovos-skill-count.openvoiceos"
COUNT_INTENT = f"{SKILL_ID}:count_to_N.intent"

# the intent-failure terminal was renamed across core releases; either spelling
# means "no skill matched the utterance"
FAILURE_TYPES = {"complete_intent_failure", "ovos.intent.unmatched"}

# spoken output is verbose (one utterance per counted number) and irrelevant to
# routing, so it is dropped from every capture
IGNORE_SPEAK = ["speak", "ovos.utterance.speak"]


def _utterance(utt, pipeline):
    session = Session("123")
    session.pipeline = pipeline
    return Message("recognizer_loop:utterance",
                   {"utterances": [utt], "lang": "en-US"},
                   {"session": session.serialize()})


def _capture(minicroft, source_message, eof_count=1, timeout=20):
    """Emit ``source_message`` and collect every bus message until the
    utterance lifecycle(s) terminate on ``ovos.utterance.handled``.

    ``eof_count`` > 1 spans several concurrent lifecycles that each terminate on
    that topic (e.g. a stop that interrupts a still-running skill: the stop
    dispatch and the interrupted skill both emit their own terminal).
    """
    capture = CaptureSession(minicroft,
                             eof_msgs=["ovos.utterance.handled"],
                             eof_count=eof_count,
                             ignore_messages=IGNORE_SPEAK)
    capture.capture(source_message, timeout)
    return capture.finish()


def _types(responses):
    return {m.msg_type for m in responses}


def _has_response_result(responses, msg_type, skill_id):
    """True if a ``msg_type`` message reporting a successful stop for
    ``skill_id`` was seen (result flag riding either in data or defaulting True).
    """
    for m in responses:
        if m.msg_type == msg_type and m.data.get("skill_id") == skill_id \
                and m.data.get("result", True):
            return True
    return False


class TestStopNoSkills(TestCase):

    def setUp(self):
        LOG.set_level("DEBUG")
        self.minicroft = get_minicroft([])

    def tearDown(self):
        if self.minicroft:
            self.minicroft.stop()
        LOG.set_level("CRITICAL")

    def test_exact(self):
        # an exact "stop" with no active skill routes through the stop pipeline
        # as a global stop
        responses = _capture(
            self.minicroft,
            _utterance("stop", ['ovos-stop-pipeline-plugin-high']))
        types = _types(responses)

        self.assertIn("stop.openvoiceos.activate", types)  # stop counts as active
        self.assertIn("stop:global", types)                # global stop, no active skill
        self.assertIn("mycroft.stop", types)
        self.assertIn("ovos.utterance.handled", types)

    def test_not_exact_high(self):
        # a fuzzy "could you stop that" is below the high-confidence stop
        # threshold, so nothing matches and the utterance fails cleanly
        responses = _capture(
            self.minicroft,
            _utterance("could you stop that", ['ovos-stop-pipeline-plugin-high']))
        types = _types(responses)

        self.assertTrue(FAILURE_TYPES & types,
                        f"expected an intent failure terminal, got {types}")
        self.assertNotIn("stop:global", types)  # no stop was dispatched
        self.assertNotIn("mycroft.stop", types)

    def test_not_exact_med(self):
        # the same fuzzy phrasing clears the medium-confidence threshold and
        # routes as a global stop
        responses = _capture(
            self.minicroft,
            _utterance("could you stop that", ['ovos-stop-pipeline-plugin-medium']))
        types = _types(responses)

        self.assertIn("stop.openvoiceos.activate", types)
        self.assertIn("stop:global", types)
        self.assertIn("mycroft.stop", types)
        self.assertIn("ovos.utterance.handled", types)


class TestCountSkills(TestCase):

    def setUp(self):
        LOG.set_level("DEBUG")
        self.minicroft = get_minicroft([SKILL_ID])

    def tearDown(self):
        if self.minicroft:
            self.minicroft.stop()
        LOG.set_level("CRITICAL")

    def test_count(self):
        # "count to 3" matches the padatious count intent and runs to completion
        responses = _capture(
            self.minicroft,
            _utterance("count to 3",
                       ['ovos-stop-pipeline-plugin-high',
                        "ovos-padatious-pipeline-plugin-high"]),
            timeout=30)
        types = _types(responses)

        self.assertIn(COUNT_INTENT, types)                 # intent routed to the skill
        self.assertIn("mycroft.skill.handler.complete", types)  # handler ran to the end
        self.assertIn("ovos.utterance.handled", types)

    def test_count_infinity_active(self):
        # count forever, then stop while the skill is in the active list: the
        # stop pipeline targets the running skill directly
        session = Session("123")
        session.pipeline = ['ovos-stop-pipeline-plugin-high',
                            "ovos-padatious-pipeline-plugin-high"]

        def make_it_count():
            session.activate_skill(SKILL_ID)  # ensure in active skill list
            self.minicroft.bus.emit(
                Message("recognizer_loop:utterance",
                        {"utterances": ["count to infinity"], "lang": "en-US"},
                        {"session": session.serialize()}))

        create_daemon(make_it_count)
        time.sleep(3)

        # the stop dispatch and the interrupted count both terminate on
        # ovos.utterance.handled, so span both lifecycles
        responses = _capture(
            self.minicroft,
            Message("recognizer_loop:utterance",
                    {"utterances": ["stop"], "lang": "en-US"},
                    {"session": session.serialize()}),
            eof_count=2, timeout=20)
        types = _types(responses)

        self.assertIn("stop:skill", types)  # targeted stop, not global
        self.assertNotIn("stop:global", types)
        self.assertTrue(
            _has_response_result(responses, f"{SKILL_ID}.stop.response", SKILL_ID),
            "expected the count skill to acknowledge the stop")

    def test_count_infinity_global(self):
        # count forever, then stop with the skill NOT in this Session's active
        # list: global stop matches instead and still stops the running skill
        session = Session("123")
        session.pipeline = ['ovos-stop-pipeline-plugin-high',
                            "ovos-padatious-pipeline-plugin-high"]

        def make_it_count():
            self.minicroft.bus.emit(
                Message("recognizer_loop:utterance",
                        {"utterances": ["count to infinity"], "lang": "en-US"},
                        {"session": session.serialize()}))

        create_daemon(make_it_count)
        time.sleep(3)

        responses = _capture(
            self.minicroft,
            Message("recognizer_loop:utterance",
                    {"utterances": ["stop"], "lang": "en-US"},
                    {"session": session.serialize()}),
            eof_count=2, timeout=20)
        types = _types(responses)

        self.assertIn("stop:global", types)  # global stop, skill not active
        self.assertIn("mycroft.stop", types)
        self.assertTrue(
            _has_response_result(responses, f"{SKILL_ID}.stop.response", SKILL_ID),
            "expected the running count skill to acknowledge the global stop")
