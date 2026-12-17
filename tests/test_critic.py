"""The critic is asked for again while its server refuses it, as platoon asks for the policy's training client: a
refusal that asking again may change (a busy server, a lost connection) is asked again, until the timeout; a final
refusal (a key the server does not take) and any other error are raised at once."""

import httpx
import pytest
import tinker

from platoon_critic import critic


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(critic, "CREATE_FIRST_WAIT_S", 0.0)


def status_error(code: int) -> tinker.APIStatusError:
    response = httpx.Response(code, request=httpx.Request("POST", "http://critic"))
    return tinker.APIStatusError(f"status {code}", response=response, body=None)


def refusing(*errors):
    """A ``create`` that raises ``errors`` in turn, then gives the critic."""

    asks = []

    async def create():
        asks.append(len(asks))
        if len(asks) <= len(errors):
            raise errors[len(asks) - 1]
        return "critic"

    return create, asks


async def test_the_critic_is_asked_for_again_while_the_server_refuses_it():
    create, asks = refusing(status_error(400), ConnectionError("reset"), TimeoutError())
    assert await critic.create_client(create) == "critic"
    assert len(asks) == 4


@pytest.mark.parametrize("error", [status_error(401), RuntimeError("not the server's")])
async def test_a_final_refusal_or_another_error_is_raised_at_once(error):
    create, asks = refusing(error)
    with pytest.raises(type(error)):
        await critic.create_client(create)
    assert len(asks) == 1


async def test_the_refusal_is_raised_once_the_time_to_ask_runs_out(monkeypatch):
    monkeypatch.setattr(critic, "CREATE_TIMEOUT_S", 0.0)
    create, asks = refusing(status_error(400))
    with pytest.raises(tinker.APIStatusError):
        await critic.create_client(create)
    assert len(asks) == 1
