import pytest

from reference import travel_data


@pytest.fixture
def travel():
    return travel_data()
