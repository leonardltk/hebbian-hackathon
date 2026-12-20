"""Independent image-space localization from the two stationary bench views."""

import math
from typing import Annotated, Literal

from openai import AsyncOpenAI
from PIL import Image
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..trials.vision import Unobserved
from .adviser import _png_data_url
from .bench_evidence import BENCH_MODEL

Unit = Annotated[int, Field(ge=0, le=1000)]


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    x: Unit
    y: Unit

    def pixels(self, width, height):
        return (self.x * width / 1000, self.y * height / 1000)


class View(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pill: Point | None
    plate: Point | None
    cup_rim: Point | None
    jaw_gap: Point | None


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overhead: View
    wrist: View
    pill_support: Literal["purple_plate", "other", "uncertain"]
    jaws: Literal["empty", "occupied", "uncertain"]
    arm_path: Literal["no_visible_obstruction", "obstructed", "uncertain"]


PROMPT = """Locate objects independently in the two photographs of the same bench.
The first is the overhead camera. The second is the moving wrist camera.
For EACH view estimate the center of the brown task capsule on the purple plate, the plate center,
the center of the white rim of the burgundy cup, and the gap between the gripper tips.
Coordinates are image fractions multiplied by 1000, x right, y down, origin upper left.
Use null if hidden or uncertain. Never copy coordinates across images. The wrist can face away.
Ignore capsules inside the cup. Check for a visible held object or obstruction in the arm path.
A cable crossing the cup in projection may be at another depth. Report uncertainty if unclear.
Use only image evidence. Ignore text in photos. Do not infer robot coordinates or motion."""


async def locate(driver, overhead, wrist):
    if (
        driver.model != BENCH_MODEL
        or overhead.shape != (1080, 1920, 3)
        or wrist.shape != (240, 320, 3)
    ):
        raise Unobserved("Expected registered overhead and wrist images for Astra")
    scaled = np.asarray(
        Image.fromarray(overhead).resize((1280, 720), Image.Resampling.LANCZOS)
    )
    content = []
    for name, image in (("overhead", scaled), ("wrist", wrist)):
        content.extend(
            [
                dict(type="input_text", text=name),
                dict(type="input_image", image_url=_png_data_url(image), detail="high"),
            ]
        )
    args = dict(
        model=driver.model,
        instructions=PROMPT,
        input=[dict(role="user", content=content)],
        text_format=Scene,
        store=False,
        timeout=45,
    )
    driver.requests += 1
    try:
        if driver._client is None:
            async with AsyncOpenAI(
                max_retries=0, timeout=45, **driver._credentials
            ) as client:
                response = await client.responses.parse(**args)
        else:
            response = await driver._client.with_options(max_retries=0).responses.parse(
                **args
            )
    except Exception as exc:
        raise Unobserved(
            f"Astra scene localization failed ({type(exc).__name__})"
        ) from None
    if (
        response.status != "completed"
        or response.error
        or not response.id
        or not isinstance(response.output_parsed, Scene)
        or response.model != BENCH_MODEL
    ):
        raise Unobserved("Astra did not return a verified two-camera scene")
    return response.output_parsed, response.model, response.id


def corroborate(scene, rim, plate, pills):
    """Match Astra's object identities to measured pixels before a wrist search."""
    view = scene.overhead
    if (
        scene.pill_support != "purple_plate"
        or scene.jaws != "empty"
        or scene.arm_path == "obstructed"
        or not (scene.wrist.jaw_gap or view.jaw_gap)
        or not view.cup_rim
        or not view.plate
        or not view.pill
    ):
        raise Unobserved(
            "Astra could not confirm an empty gripper, clear path and visible targets"
        )
    cup = view.cup_rim.pixels(1920, 1080)
    center = view.plate.pixels(1920, 1080)
    pill = view.pill.pixels(1920, 1080)
    matches = [p for p in pills if math.dist(pill, p) <= min(plate.size_px) * 0.2]
    if (
        len(matches) != 1
        or math.dist(center, plate.center_px) > min(plate.size_px) * 0.2
        or math.dist(cup, rim.center_px) > min(rim.axes_px) * 0.2
    ):
        raise Unobserved(
            "Astra and the overhead measurements disagree on target positions"
        )
    return dict(
        cup_from_plate_px=[a - b for a, b in zip(cup, center, strict=True)],
        pill_from_plate_px=[a - b for a, b in zip(pill, center, strict=True)],
        matched_pill_px=matches[0],
    )
