import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from PyQt6.QtGui import QImage

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import (
    CheckpointInput,
    ConditioningInput,
    ControlInput,
    CustomWorkflowInput,
    FillMode,
    ImageInput,
    InpaintMode,
    InpaintParams,
    LoraInput,
    RegionInput,
    SamplingInput,
    UpscaleInput,
    WorkflowInput,
    WorkflowKind,
)
from ai_diffusion.backend.client import (
    CheckpointInfo,
    Client,
    ClientEvent,
    ClientModels,
    resolve_arch,
)
from ai_diffusion.backend.cloud_client import CloudClient
from ai_diffusion.backend.comfy_client import ComfyClient, _find_text_encoder_models
from ai_diffusion.backend.comfy_workflow import ComfyWorkflow
from ai_diffusion.backend.resources import ControlMode, ResourceKind, resource_id
from ai_diffusion.backend.workflow import detect_inpaint
from ai_diffusion.files import File, FileCollection, FileFormat, FileLibrary, FileSource
from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.pose import Pose
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Arch, Style
from ai_diffusion.util import ensure

from .config import image_dir, reference_dir, result_dir, test_dir
from .workflow_common import client as client  # noqa: PLC0414
from .workflow_common import (
    create,
    default_perf,
    default_seed,
    default_style,
    dump_workflow,
    files,
    receive_images,
    run_and_save,
)
from .workflow_common import local_client as local_client  # noqa: PLC0414

_default_conditioning = ConditioningInput("")


def automatic_inpaint(
    image_extent: Extent,
    bounds: Bounds,
    sd_ver: Arch = Arch.sd15,
    cond: ConditioningInput = _default_conditioning,
):
    mode = workflow.detect_inpaint_mode(image_extent, bounds)
    params = detect_inpaint(mode, bounds, sd_ver, cond, strength=1.0)
    params.grow = max(25, int(bounds.width * 0.1))
    params.feather = max(51, int(bounds.width * 0.2))
    params.blend = 25
    return params


@pytest.mark.parametrize("is_live", [False, True])
@pytest.mark.parametrize("strength, start_step", [(1.0, 0), (0.75, 2), (0.5, 4), (0.25, 6)])
def test_fixed_step_sampling(is_live, strength, start_step):
    style = Style(Path("test_style.json"))
    style.sampler = style.live_sampler = "Qwen 2.1 Turbo - Euler"
    style.sampler_steps = style.live_sampler_steps = 42

    sampling = workflow.sampling_from_style(style, strength, is_live)
    assert sampling.sampler == "euler"
    assert sampling.scheduler == "qwen21_turbo"
    assert sampling.total_steps == 8
    assert sampling.start_step == start_step


def test_inpaint_params():
    bounds = Bounds(0, 0, 100, 100)
    no_cond = ConditioningInput("")

    a = detect_inpaint(InpaintMode.fill, bounds, Arch.sd15, no_cond, 1.0)
    assert a.fill is FillMode.blur and a.use_inpaint_model and a.use_reference

    b = detect_inpaint(InpaintMode.add_object, bounds, Arch.sd15, no_cond, 1.0)
    assert b.fill is FillMode.neutral and not b.use_condition_mask

    c = detect_inpaint(InpaintMode.replace_background, bounds, Arch.sdxl, no_cond, 1.0)
    assert c.fill is FillMode.replace and c.use_inpaint_model and not c.use_reference

    prompt = ConditioningInput("prompt")
    d = detect_inpaint(InpaintMode.add_object, bounds, Arch.sd15, prompt, 1.0)
    assert d.use_condition_mask

    prompt.control = [ControlInput(ControlMode.line_art, Image.create(Extent(4, 4)))]
    e = detect_inpaint(InpaintMode.add_object, bounds, Arch.sd15, prompt, 1.0)
    assert not e.use_condition_mask

    prompt.edit_reference = True
    f = detect_inpaint(InpaintMode.fill, bounds, Arch.sd15, prompt, 1.0)
    assert f.fill is FillMode.none

    g = detect_inpaint(InpaintMode.fill, bounds, Arch.anima, no_cond, 1.0)
    assert g.fill is FillMode.blur and g.use_inpaint_model

    h = detect_inpaint(InpaintMode.fill, bounds, Arch.flux_k, no_cond, 1.0)
    assert h.fill is FillMode.none


def test_anima_lllite_control_workflow():
    w = ComfyWorkflow()
    models = ClientModels()
    models.resources[resource_id(ResourceKind.controlnet, Arch.anima, ControlMode.universal)] = (
        "anima-lllite-anytest.safetensors"
    )
    cond = workflow.ConditioningOutput(workflow.Output(2, 0), workflow.Output(3, 0))
    control = workflow.Control(
        ControlMode.blur,
        workflow.ImageOutput(Image.create(Extent(16, 16))),
        strength=0.5,
        range=(0.1, 0.8),
    )

    model, result = workflow.apply_control(
        w,
        workflow.Output(1, 0),
        cond,
        [control],
        Extent(64, 64),
        workflow.Output(4, 0),
        models.for_arch(Arch.anima),
    )

    assert result == cond
    assert w.root[str(model.node)]["class_type"] == "ETN_control_apply"
    assert w.root[str(model.node)]["inputs"]["control_net"] == [str(model.node - 1), 1]
    assert w.root[str(model.node - 1)]["inputs"]["weights"] == "anima-lllite-anytest.safetensors"
    assert any(n["class_type"] == "ETN_control_load" for n in w.root.values())
    assert not any(n["class_type"] == "ControlNetLoader" for n in w.root.values())


def test_rmbg3_cutout_workflow():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "rmbg3_int8_convrot.safetensors": CheckpointInfo(
            "rmbg3_int8_convrot.safetensors", Arch.rmbg3, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-qwen3vl_4b-all"] = "qwen3vl_4b_int8_convrot.safetensors"
    models.resources["vae-default-rmbg3"] = "flux2-vae.safetensors"

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("rmbg3_int8_convrot.safetensors", Arch.rmbg3)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput(""), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.rmbg3))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "TextEncodeFibo2",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "ImageToMask",
        "InvertMask",
        "JoinImageWithAlpha",
        "ImageBatch",
        "BasicGuider",  # cfg == 1.0 -> no CFGGuider
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "CFGGuider" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "rmbg3_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "fibo2"
    assert clip["inputs"]["clip_name"] == "qwen3vl_4b_int8_convrot.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "flux2-vae.safetensors"

    fibo2 = next(n for n in nodes.values() if n["class_type"] == "TextEncodeFibo2")
    assert fibo2["inputs"]["prompt"] == workflow._rmbg3_instruction
    assert "images.image_1" in fibo2["inputs"]
    assert "TextGenerateV2" not in types
    assert len([n for n in nodes.values() if n["class_type"] == "CLIPLoader"]) == 1

    scheduler = next(n for n in nodes.values() if n["class_type"] == "BasicScheduler")
    assert scheduler["inputs"]["steps"] == 4

    # The final output must be a batch of two RGBA images (not a scaled/re-masked image):
    # the background first, then the separated foreground. Since ComfyUI 0.46, ImageToMask
    # does not invert the matte, and JoinImageWithAlpha applies alpha = 1 - mask, so the
    # foreground cutout requires the inverted mask.
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    batch_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageBatch")
    assert save["inputs"]["images"] == [batch_id, 0]

    mask_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageToMask")
    invert_id = next(k for k, n in nodes.items() if n["class_type"] == "InvertMask")
    assert nodes[invert_id]["inputs"]["mask"] == [mask_id, 0]
    joins = {
        tuple(n["inputs"]["alpha"]): k
        for k, n in nodes.items()
        if n["class_type"] == "JoinImageWithAlpha"
    }
    assert set(joins) == {(mask_id, 0), (invert_id, 0)}
    assert nodes[batch_id]["inputs"]["image1"] == [joins[(mask_id, 0)], 0]  # background
    assert nodes[batch_id]["inputs"]["image2"] == [joins[(invert_id, 0)], 0]  # foreground


def test_rmbg3_subject_note_workflow():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "rmbg3_int8_convrot.safetensors": CheckpointInfo(
            "rmbg3_int8_convrot.safetensors", Arch.rmbg3, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-qwen3vl_4b-all"] = "qwen3vl_4b_int8_convrot.safetensors"
    models.resources["vae-default-rmbg3"] = "flux2-vae.safetensors"

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("rmbg3_int8_convrot.safetensors", Arch.rmbg3)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("a glass vase on the left"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.rmbg3))

    nodes = w.root
    clip_loaders = [n for n in nodes.values() if n["class_type"] == "CLIPLoader"]
    assert len(clip_loaders) == 2
    assert {n["inputs"]["type"] for n in clip_loaders} == {"fibo2", "stable_diffusion"}
    assert {n["inputs"]["clip_name"] for n in clip_loaders} == {
        "qwen3vl_4b_int8_convrot.safetensors"
    }

    generate_id = next(k for k, n in nodes.items() if n["class_type"] == "TextGenerateV2")
    generate = nodes[generate_id]
    assert generate["inputs"]["system_prompt"] == workflow._rmbg3_system_prompt
    assert "a glass vase on the left" in generate["inputs"]["prompt"]
    assert generate["inputs"]["use_default_template"] is True
    assert generate["inputs"]["sampling_mode"] == "on"
    assert generate["inputs"]["sampling_mode.seed"] == 0
    assert generate["inputs"]["sampling_mode.top_k"] == 64
    assert "images.image1" in generate["inputs"]

    fibo2 = next(n for n in nodes.values() if n["class_type"] == "TextEncodeFibo2")
    assert fibo2["inputs"]["prompt"] == [generate_id, 0]
    assert any(n["class_type"] == "ImageBatch" for n in nodes.values())


def test_rmbg3_keeps_source_resolution():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "rmbg3_int8_convrot.safetensors": CheckpointInfo(
            "rmbg3_int8_convrot.safetensors", Arch.rmbg3, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-qwen3vl_4b-all"] = "qwen3vl_4b_int8_convrot.safetensors"
    models.resources["vae-default-rmbg3"] = "flux2-vae.safetensors"

    image = Image.create(Extent(1920, 1080))
    # prepare_diffusion_input rounds 1080 up to 1088 (multiple of 16); RMBG must not resize to it.
    extent = workflow.ScaledExtent(
        Extent(1920, 1080), Extent(1920, 1088), Extent(1920, 1088), Extent(1920, 1080)
    )
    checkpoint = CheckpointInput("rmbg3_int8_convrot.safetensors", Arch.rmbg3)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput(""), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.rmbg3))

    assert not any(n["class_type"] == "ImageScale" for n in w.root.values())


def fibo2_edit_models():
    models = ClientModels()
    models.checkpoints = {
        "fibo2_edit_turbo_int8_convrot.safetensors": CheckpointInfo(
            "fibo2_edit_turbo_int8_convrot.safetensors", Arch.fibo2_e, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-qwen3vl_4b-all"] = "qwen3vl_4b_bf16.safetensors"
    models.resources["vae-default-fibo2_e"] = "flux2-vae.safetensors"
    return models


def test_fibo2_edit_turbo_workflow():
    w = ComfyWorkflow()
    models = fibo2_edit_models()

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("fibo2_edit_turbo_int8_convrot.safetensors", Arch.fibo2_e)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("turn the coat black"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.fibo2_e)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "TextEncodeFibo2",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "BasicGuider",  # cfg == 1.0 -> no CFGGuider
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "CFGGuider" not in types
    # Normal RGB output: no matte/alpha post-processing (unlike RMBG 3.0)
    assert "ImageToMask" not in types
    assert "JoinImageWithAlpha" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "fibo2_edit_turbo_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "fibo2"
    assert clip["inputs"]["clip_name"] == "qwen3vl_4b_bf16.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "flux2-vae.safetensors"

    fibo2 = next(n for n in nodes.values() if n["class_type"] == "TextEncodeFibo2")
    # The user prompt is the edit instruction, passed through verbatim (not a node link)
    assert fibo2["inputs"]["prompt"] == "turn the coat black"
    assert fibo2["inputs"]["negative_prompt"] == ""
    assert "images.image_1" in fibo2["inputs"]
    # The source is cropped to a size matching the canvas's aspect ratio (512x512 here);
    # RMBG instead lets the node pick its trained bucket (0/0).
    assert fibo2["inputs"]["width"] == 512
    assert fibo2["inputs"]["height"] == 512

    scheduler = next(n for n in nodes.values() if n["class_type"] == "BasicScheduler")
    assert scheduler["inputs"]["steps"] == 4

    # The final output is a plain decoded image (no scaling needed at 512x512)
    decode_id = next(k for k, n in nodes.items() if n["class_type"] == "VAEDecode")
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    assert save["inputs"]["images"] == [decode_id, 0]


def test_fibo2_edit_turbo_refine_region():
    w = ComfyWorkflow()
    models = fibo2_edit_models()

    image = Image.create(Extent(1920, 1080))
    images = ImageInput.from_extent(image.extent)
    images.initial_image = image
    bounds = Bounds(128, 128, 512, 256)
    images.hires_mask = Mask.rectangle(bounds, Bounds(0, 0, *image.extent)).to_image()
    checkpoint = CheckpointInput("fibo2_edit_turbo_int8_convrot.safetensors", Arch.fibo2_e)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("turn the coat black"), sampling)
    inpaint = InpaintParams(InpaintMode.fill, bounds)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine_region(
        w, images, checkpoint, cond, sampling, inpaint, misc, models.for_arch(Arch.fibo2_e)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "TextEncodeFibo2",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "ImageCrop",
        "ETN_SaveImageCache",
    ):
        assert node_type in types, f"Missing {node_type}"
    # The generic path would restrict denoising to the selection; the node edits the
    # whole image instead
    assert "SetLatentNoiseMask" not in types
    # The source is not rescaled to a multiple of 16 before the node (it does its
    # own center crop)
    assert "ImageScale" not in types

    fibo2 = next(n for n in nodes.values() if n["class_type"] == "TextEncodeFibo2")
    assert fibo2["inputs"]["prompt"] == "turn the coat black"
    # The result size matches the canvas's 16:9 aspect ratio (not 1920x1080, which is not
    # a multiple of 16, and not 1920x1088, which would crop the source into a new aspect).
    assert fibo2["inputs"]["width"] == 1792
    assert fibo2["inputs"]["height"] == 1008

    # The selection is only a compositing boundary: the whole-image result is cropped
    # to the selected region.
    crop = next(n for n in nodes.values() if n["class_type"] == "ImageCrop")
    assert crop["inputs"]["x"] == bounds.x
    assert crop["inputs"]["y"] == bounds.y
    assert crop["inputs"]["width"] == bounds.width
    assert crop["inputs"]["height"] == bounds.height
    crop_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageCrop")
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    assert save["inputs"]["images"] == [crop_id, 0]


def test_fibo2_edit_turbo_keeps_aspect_ratio():
    w = ComfyWorkflow()
    models = fibo2_edit_models()

    image = Image.create(Extent(1920, 1080))
    # prepare_diffusion_input rounds 1080 up to 1088 (multiple of 16), which changes the
    # canvas's 16:9 aspect ratio; the node must receive an aspect-matched size instead,
    # so its center-crop doesn't stretch the edit (regression for the stretched output).
    extent = workflow.ScaledExtent(
        Extent(1920, 1080), Extent(1920, 1088), Extent(1920, 1088), Extent(1920, 1080)
    )
    checkpoint = CheckpointInput("fibo2_edit_turbo_int8_convrot.safetensors", Arch.fibo2_e)
    sampling = SamplingInput("euler", "simple", 1.0, 4, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("turn the coat black"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.fibo2_e)
    )

    fibo2 = next(n for n in w.root.values() if n["class_type"] == "TextEncodeFibo2")
    # 1792x1008 is the multiple-of-16 size with the canvas's 16:9 aspect ratio that is
    # closest in area to 1920x1080 (not 1920x1088, which would crop the source).
    assert fibo2["inputs"]["width"] == 1792
    assert fibo2["inputs"]["height"] == 1008


def qwen21_remove_background_models():
    models = ClientModels()
    models.checkpoints = {
        "qwen_image_2.1_turbo_int8_convrot.safetensors": CheckpointInfo(
            "qwen_image_2.1_turbo_int8_convrot.safetensors", Arch.qwen2, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-qwen_3vl_8b-qwen2"] = "qwen3vl_8b_int8_convrot.safetensors"
    models.resources["vae-default-qwen2"] = "qwen_image_2.1_vae_bf16.safetensors"
    return models


def test_qwen21_remove_background_workflow():
    w = ComfyWorkflow()
    models = qwen21_remove_background_models()

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("qwen_image_2.1_turbo_int8_convrot.safetensors", Arch.qwen2)
    sampling = SamplingInput("euler", "qwen21_turbo", 1.0, 8, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("", remove_background=True), sampling)
    # A non-zero NSFW sensitivity would be applied on the normal refine path;
    # it must not resample the matte.
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.qwen2))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "TextEncodeQwenImage21",
        "VAEEncode",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "ImageToMask",
        "InvertMask",
        "JoinImageWithAlpha",
        "ImageBatch",
        "ETN_SaveImageCache",
        "BasicGuider",  # cfg == 1.0 -> no CFGGuider
    ):
        assert node_type in types, f"Missing {node_type}"
    # The fixed instruction bypasses the prompt enhancer, and the NSFW filter
    # only handles 3-channel images, so it must be skipped on this path.
    assert "ETN_NSFWFilter" not in types
    assert "TextGenerateV2" not in types
    assert "CFGGuider" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "qwen_image_2.1_turbo_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "qwen_image"
    assert clip["inputs"]["clip_name"] == "qwen3vl_8b_int8_convrot.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "qwen_image_2.1_vae_bf16.safetensors"

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeQwenImage21")
    assert encode["inputs"]["prompt"] == workflow._qwen21_remove_background_prompt
    assert "images.image_1" in encode["inputs"]
    assert len([n for n in nodes.values() if n["class_type"] == "CLIPLoader"]) == 1

    # The final output must be a batch of two RGBA images (not a scaled/re-masked image):
    # the background first, then the separated foreground. The alpha channel of the
    # decoded RGBA image is the matte, and JoinImageWithAlpha applies alpha = 1 - mask,
    # so the foreground cutout requires the inverted mask.
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    batch_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageBatch")
    assert save["inputs"]["images"] == [batch_id, 0]

    mask_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageToMask")
    assert nodes[mask_id]["inputs"]["channel"] == "alpha"
    invert_id = next(k for k, n in nodes.items() if n["class_type"] == "InvertMask")
    assert nodes[invert_id]["inputs"]["mask"] == [mask_id, 0]
    joins = {
        tuple(n["inputs"]["alpha"]): k
        for k, n in nodes.items()
        if n["class_type"] == "JoinImageWithAlpha"
    }
    assert set(joins) == {(mask_id, 0), (invert_id, 0)}
    assert nodes[batch_id]["inputs"]["image1"] == [joins[(mask_id, 0)], 0]  # background
    assert nodes[batch_id]["inputs"]["image2"] == [joins[(invert_id, 0)], 0]  # foreground


def test_qwen21_remove_background_region_workflow():
    w = ComfyWorkflow()
    models = qwen21_remove_background_models()

    image = Image.create(Extent(512, 512))
    images = ImageInput.from_extent(image.extent)
    images.initial_image = image
    bounds = Bounds(64, 64, 256, 256)
    images.hires_mask = Mask.rectangle(bounds, Bounds(0, 0, *image.extent)).to_image()
    checkpoint = CheckpointInput("qwen_image_2.1_turbo_int8_convrot.safetensors", Arch.qwen2)
    sampling = SamplingInput("euler", "qwen21_turbo", 1.0, 8, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("", remove_background=True), sampling)
    inpaint = InpaintParams(InpaintMode.remove_background, bounds)
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine_region(
        w, images, checkpoint, cond, sampling, inpaint, misc, models.for_arch(Arch.qwen2)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "TextEncodeQwenImage21",
        "VAEEncode",
        "VAEDecode",
        "ImageToMask",
        "InvertMask",
        "JoinImageWithAlpha",
        "ImageBatch",
        "ImageCrop",
        "ETN_SaveImageCache",
    ):
        assert node_type in types, f"Missing {node_type}"
    # Like refine, the NSFW filter is skipped and the user prompt is ignored
    assert "ETN_NSFWFilter" not in types
    assert "TextGenerateV2" not in types

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeQwenImage21")
    assert encode["inputs"]["prompt"] == workflow._qwen21_remove_background_prompt

    # The selection is only a compositing boundary: the edit is computed over the
    # whole image, then the batch is cropped to the selected region.
    batch_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageBatch")
    crop_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageCrop")
    crop = nodes[crop_id]
    assert crop["inputs"]["image"] == [batch_id, 0]
    assert crop["inputs"]["x"] == bounds.x
    assert crop["inputs"]["y"] == bounds.y
    assert crop["inputs"]["width"] == bounds.width
    assert crop["inputs"]["height"] == bounds.height
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    assert save["inputs"]["images"] == [crop_id, 0]


def ming_models():
    models = ClientModels()
    models.checkpoints = {
        "ming_image_0.2_design_int8_convrot.safetensors": CheckpointInfo(
            "ming_image_0.2_design_int8_convrot.safetensors", Arch.ming, FileFormat.diffusion
        )
    }
    models.resources["text_encoder-ming_image_0.2_ling_mini_2.0-all"] = (
        "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"
    )
    models.resources["vae-default-ming"] = "ming_image_vae_bf16.safetensors"
    return models


def test_ming_t2i_workflow():
    w = ComfyWorkflow()
    models = ming_models()

    extent = workflow.ScaledExtent.no_scaling(Extent(1024, 1024))
    checkpoint = CheckpointInput("ming_image_0.2_design_int8_convrot.safetensors", Arch.ming)
    sampling = SamplingInput("euler", "simple", 1.0, 12, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("a cute robot"), sampling)
    # A non-zero NSFW sensitivity would be applied on the normal path, but the RGBA
    # output of the Ming VAE cannot be filtered.
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.generate(w, checkpoint, extent, cond, sampling, misc, models.for_arch(Arch.ming))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "ModelAttentionBackend",
        "ModelSamplingFlux",
        "CLIPTextEncode",
        "BasicGuider",  # no CFG, so no CFGGuider
        "BasicScheduler",
        "KSamplerSelect",
        "EmptyLatentImage",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "CFGGuider" not in types
    assert "SamplerLCM" not in types  # t2i uses a plain sampler
    assert "ETN_NSFWFilter" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "ming_image_0.2_design_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "qwen_image"
    assert clip["inputs"]["clip_name"] == "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "ming_image_vae_bf16.safetensors"

    # Model patches from the official template: attention backend, then flux shift schedule
    attention = next(n for n in nodes.values() if n["class_type"] == "ModelAttentionBackend")
    assert attention["inputs"]["attention"] == "pytorch attention"
    assert attention["inputs"]["model"] == [
        next(k for k, n in nodes.items() if n["class_type"] == "UNETLoader"),
        0,
    ]
    flux_sampling = next(n for n in nodes.values() if n["class_type"] == "ModelSamplingFlux")
    assert flux_sampling["inputs"]["max_shift"] == pytest.approx(1.15)
    assert flux_sampling["inputs"]["base_shift"] == pytest.approx(0.5)
    assert flux_sampling["inputs"]["width"] == 1024
    assert flux_sampling["inputs"]["height"] == 1024

    scheduler = next(n for n in nodes.values() if n["class_type"] == "BasicScheduler")
    assert scheduler["inputs"]["scheduler"] == "simple"
    assert scheduler["inputs"]["steps"] == 12
    sampler = next(n for n in nodes.values() if n["class_type"] == "KSamplerSelect")
    assert sampler["inputs"]["sampler_name"] == "euler"
    latent = next(n for n in nodes.values() if n["class_type"] == "EmptyLatentImage")
    assert latent["inputs"] == {"width": 1024, "height": 1024, "batch_size": 1}
    assert "TextEncodeMingImageEdit" not in types


def test_ming_edit_workflow():
    w = ComfyWorkflow()
    models = ming_models()

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("ming_image_0.2_design_int8_convrot.safetensors", Arch.ming)
    sampling = SamplingInput("euler", "simple", 1.0, 12, 0, default_seed)
    cond = workflow.Conditioning.from_input(
        ConditioningInput("make it night", edit_reference=True), sampling
    )
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.ming))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "ModelAttentionBackend",
        "ModelSamplingFlux",
        "TextEncodeMingImageEdit",
        "VAEEncode",
        "BasicGuider",  # single conditioning, so no CFGGuider
        "BasicScheduler",
        "SamplerLCM",  # the edit graph samples with the LCM sampler
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "CFGGuider" not in types
    assert "CLIPTextEncode" not in types  # the reference encode replaces plain text encode
    assert "EmptyLatentImage" not in types  # the source image is VAE-encoded as the latent
    assert "ETN_NSFWFilter" not in types

    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "qwen_image"
    assert clip["inputs"]["clip_name"] == "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "ming_image_vae_bf16.safetensors"

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeMingImageEdit")
    assert encode["inputs"]["prompt"] == "make it night"
    assert "images.image_1" in encode["inputs"]

    sampler = next(n for n in nodes.values() if n["class_type"] == "SamplerLCM")
    assert sampler["inputs"] == {"s_noise": 1.02, "s_noise_end": 1, "noise_clip_std": 0}
    scheduler = next(n for n in nodes.values() if n["class_type"] == "BasicScheduler")
    assert scheduler["inputs"]["scheduler"] == "simple"
    assert scheduler["inputs"]["steps"] == 12


def test_ming_remove_background_workflow():
    w = ComfyWorkflow()
    models = ming_models()

    image = Image.create(Extent(512, 512))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("ming_image_0.2_design_int8_convrot.safetensors", Arch.ming)
    sampling = SamplingInput("euler", "simple", 1.0, 12, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("", remove_background=True), sampling)
    # A non-zero NSFW sensitivity would be applied on the normal refine path;
    # it must not resample the matte.
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine(w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.ming))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "ModelAttentionBackend",
        "ModelSamplingFlux",
        "TextEncodeMingImageEdit",
        "VAEEncode",
        "SamplerLCM",  # the edit graph samples with the LCM sampler
        "SamplerCustomAdvanced",
        "VAEDecode",
        "ImageToMask",
        "InvertMask",
        "JoinImageWithAlpha",
        "ImageBatch",
        "ETN_SaveImageCache",
        "BasicGuider",  # cfg == 1.0 -> no CFGGuider
    ):
        assert node_type in types, f"Missing {node_type}"
    # The fixed instruction bypasses the user prompt, and the NSFW filter
    # only handles 3-channel images, so it must be skipped on this path.
    assert "ETN_NSFWFilter" not in types
    assert "CFGGuider" not in types

    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "qwen_image"
    assert clip["inputs"]["clip_name"] == "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "ming_image_vae_bf16.safetensors"

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeMingImageEdit")
    # The fixed instruction replaces the (ignored) user prompt
    assert encode["inputs"]["prompt"] == workflow._ming_remove_background_prompt
    assert "images.image_1" in encode["inputs"]

    # The final output must be a batch of two RGBA images (not a scaled/re-masked image):
    # the background first, then the separated foreground. The alpha channel of the
    # decoded RGBA image is the matte, and JoinImageWithAlpha applies alpha = 1 - mask,
    # so the foreground cutout requires the inverted mask.
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    batch_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageBatch")
    assert save["inputs"]["images"] == [batch_id, 0]

    mask_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageToMask")
    assert nodes[mask_id]["inputs"]["channel"] == "alpha"
    invert_id = next(k for k, n in nodes.items() if n["class_type"] == "InvertMask")
    assert nodes[invert_id]["inputs"]["mask"] == [mask_id, 0]
    joins = {
        tuple(n["inputs"]["alpha"]): k
        for k, n in nodes.items()
        if n["class_type"] == "JoinImageWithAlpha"
    }
    assert set(joins) == {(mask_id, 0), (invert_id, 0)}
    assert nodes[batch_id]["inputs"]["image1"] == [joins[(mask_id, 0)], 0]  # background
    assert nodes[batch_id]["inputs"]["image2"] == [joins[(invert_id, 0)], 0]  # foreground


def test_ming_remove_background_region_workflow():
    w = ComfyWorkflow()
    models = ming_models()

    image = Image.create(Extent(512, 512))
    images = ImageInput.from_extent(image.extent)
    images.initial_image = image
    bounds = Bounds(64, 64, 256, 256)
    images.hires_mask = Mask.rectangle(bounds, Bounds(0, 0, *image.extent)).to_image()
    checkpoint = CheckpointInput("ming_image_0.2_design_int8_convrot.safetensors", Arch.ming)
    sampling = SamplingInput("euler", "simple", 1.0, 12, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("", remove_background=True), sampling)
    inpaint = InpaintParams(InpaintMode.remove_background, bounds)
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine_region(
        w, images, checkpoint, cond, sampling, inpaint, misc, models.for_arch(Arch.ming)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "TextEncodeMingImageEdit",
        "VAEEncode",
        "SamplerLCM",
        "VAEDecode",
        "ImageToMask",
        "InvertMask",
        "JoinImageWithAlpha",
        "ImageBatch",
        "ImageCrop",
        "ETN_SaveImageCache",
    ):
        assert node_type in types, f"Missing {node_type}"
    # Like refine, the NSFW filter is skipped and the user prompt is ignored
    assert "ETN_NSFWFilter" not in types

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeMingImageEdit")
    assert encode["inputs"]["prompt"] == workflow._ming_remove_background_prompt

    # The selection is only a compositing boundary: the edit is computed over the
    # whole image, then the batch is cropped to the selected region.
    batch_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageBatch")
    crop_id = next(k for k, n in nodes.items() if n["class_type"] == "ImageCrop")
    crop = nodes[crop_id]
    assert crop["inputs"]["image"] == [batch_id, 0]
    assert crop["inputs"]["x"] == bounds.x
    assert crop["inputs"]["y"] == bounds.y
    assert crop["inputs"]["width"] == bounds.width
    assert crop["inputs"]["height"] == bounds.height
    save = next(n for n in nodes.values() if n["class_type"] == "ETN_SaveImageCache")
    assert save["inputs"]["images"] == [crop_id, 0]


def mage_models():
    models = ClientModels()
    models.checkpoints = {
        "mage_flow_int8_convrot.safetensors": CheckpointInfo(
            "mage_flow_int8_convrot.safetensors", Arch.mage, FileFormat.diffusion
        ),
        "mage_flow_edit_int8_convrot.safetensors": CheckpointInfo(
            "mage_flow_edit_int8_convrot.safetensors", Arch.mage_e, FileFormat.diffusion
        ),
    }
    models.resources["text_encoder-qwen_3vl_4b-all"] = "qwen3vl_4b_bf16.safetensors"
    models.resources["vae-default-mage"] = "mage_flow_vae_bf16.safetensors"
    models.resources["vae-default-mage_e"] = "mage_flow_vae_bf16.safetensors"
    return models


def test_mage_t2i_workflow():
    w = ComfyWorkflow()
    models = mage_models()

    extent = workflow.ScaledExtent.no_scaling(Extent(1024, 1024))
    checkpoint = CheckpointInput("mage_flow_int8_convrot.safetensors", Arch.mage)
    sampling = SamplingInput("euler", "simple", 5.0, 30, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("a cute robot"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.generate(w, checkpoint, extent, cond, sampling, misc, models.for_arch(Arch.mage))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "TextEncodeMageFlowEdit",
        "EmptyFlux2LatentImage",
        "CFGGuider",  # CFG > 1 uses the CFGGuider
        "BasicScheduler",
        "KSamplerSelect",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "EmptyLatentImage" not in types  # 128-channel Flux 2 latent format
    assert "BasicGuider" not in types
    assert "ETN_NSFWFilter" in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "mage_flow_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "mage"
    assert clip["inputs"]["clip_name"] == "qwen3vl_4b_bf16.safetensors"
    vae = next(n for n in nodes.values() if n["class_type"] == "VAELoader")
    assert vae["inputs"]["vae_name"] == "mage_flow_vae_bf16.safetensors"

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeMageFlowEdit")
    # No images in T2I mode; explicit width/height must be passed
    assert not any(k.startswith("images.image_") for k in encode["inputs"])
    assert encode["inputs"]["width"] == 1024
    assert encode["inputs"]["height"] == 1024
    assert encode["inputs"]["batch_size"] == 1

    latent = next(n for n in nodes.values() if n["class_type"] == "EmptyFlux2LatentImage")
    assert latent["inputs"]["width"] == 1024 and latent["inputs"]["height"] == 1024

    guider = next(n for n in nodes.values() if n["class_type"] == "CFGGuider")
    assert guider["inputs"]["cfg"] == pytest.approx(5.0)
    scheduler = next(n for n in nodes.values() if n["class_type"] == "BasicScheduler")
    assert scheduler["inputs"]["scheduler"] == "simple"
    assert scheduler["inputs"]["steps"] == 30
    sampler = next(n for n in nodes.values() if n["class_type"] == "KSamplerSelect")
    assert sampler["inputs"]["sampler_name"] == "euler"


def test_mage_edit_workflow():
    w = ComfyWorkflow()
    models = mage_models()

    image = Image.create(Extent(1024, 1024))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("mage_flow_edit_int8_convrot.safetensors", Arch.mage_e)
    sampling = SamplingInput("euler", "simple", 5.0, 30, 0, default_seed)
    cond = workflow.Conditioning.from_input(
        ConditioningInput("make it night", edit_reference=True), sampling
    )
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.mage_e)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "TextEncodeMageFlowEdit",
        "EmptyFlux2LatentImage",
        "CFGGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    # The edit model regenerates from an empty latent; the source image is attached
    # as a reference, not VAE-encoded into the sampled latent.
    assert "VAEEncode" not in types
    assert "SetLatentNoiseMask" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "mage_flow_edit_int8_convrot.safetensors"
    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "mage"

    encode = next(n for n in nodes.values() if n["class_type"] == "TextEncodeMageFlowEdit")
    assert encode["inputs"]["prompt"] == "make it night"
    assert "images.image_1" in encode["inputs"]
    assert encode["inputs"]["width"] == 1024
    assert encode["inputs"]["height"] == 1024

    latent_id = next(k for k, n in nodes.items() if n["class_type"] == "EmptyFlux2LatentImage")
    sampler = next(n for n in nodes.values() if n["class_type"] == "SamplerCustomAdvanced")
    assert sampler["inputs"]["latent_image"] == [latent_id, 0]


def test_mage_turbo_sampler_override():
    turbo = CheckpointInput("mage_flow_turbo_int8_convrot.safetensors", Arch.mage)
    sampling = SamplingInput("dpmpp_2m", "karras", 5.5, 20, 10, 42)
    workflow._fix_mage_turbo(turbo, sampling)
    assert sampling.sampler == "euler"
    assert sampling.scheduler == "simple"
    assert sampling.cfg_scale == pytest.approx(1.0)
    assert sampling.total_steps == 4
    assert sampling.start_step == 2

    edit_turbo = CheckpointInput("mage_flow_edit_turbo_int8_convrot.safetensors", Arch.mage_e)
    edit_sampling = SamplingInput("dpmpp_2m", "karras", 5.5, 20, 0, 42)
    workflow._fix_mage_turbo(edit_turbo, edit_sampling)
    assert edit_sampling.cfg_scale == pytest.approx(1.0)
    assert edit_sampling.total_steps == 4
    assert edit_sampling.start_step == 0

    base = CheckpointInput("mage_flow_int8_convrot.safetensors", Arch.mage)
    unchanged = SamplingInput("dpmpp_2m", "karras", 5.5, 20, 10, 42)
    workflow._fix_mage_turbo(base, unchanged)
    assert unchanged.sampler == "dpmpp_2m"
    assert unchanged.scheduler == "karras"
    assert unchanged.total_steps == 20

    zimage = CheckpointInput("z_image_turbo_fp8_e4m3fn.safetensors", Arch.zimage)
    other = SamplingInput("euler_ancestral", "sgm_uniform", 1.0, 8, 0, 7)
    workflow._fix_mage_turbo(zimage, other)
    assert other.sampler == "euler_ancestral"
    assert other.scheduler == "sgm_uniform"


def moss_models():
    models = ClientModels()
    models.checkpoints = {
        "moss_image_sft_int8_convrot.safetensors": CheckpointInfo(
            "moss_image_sft_int8_convrot.safetensors", Arch.moss, FileFormat.diffusion
        )
    }
    models.loras = ["moss_image_edit_lora_rank_64_bf16.safetensors"]
    for arch in (Arch.moss, Arch.moss_e):
        models.resources[resource_id(ResourceKind.text_encoder, arch, "qwen_35_9b")] = (
            "qwen3.5_9b_w4a8_gptq.safetensors"
        )
        models.resources[resource_id(ResourceKind.vae, arch, "default")] = (
            "flux2-vae_small.safetensors"
        )
    models.resources[resource_id(ResourceKind.lora, Arch.moss_e, "edit")] = (
        "moss_image_edit_lora_rank_64_bf16.safetensors"
    )
    return models


def test_moss_t2i_workflow():
    w = ComfyWorkflow()
    models = moss_models()

    extent = workflow.ScaledExtent.no_scaling(Extent(1024, 1024))
    checkpoint = CheckpointInput("moss_image_sft_int8_convrot.safetensors", Arch.moss)
    sampling = SamplingInput("er_sde", "simple", 2.5, 25, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("a cute robot"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.generate(w, checkpoint, extent, cond, sampling, misc, models.for_arch(Arch.moss))

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "EmptyLatentImage",  # T2I workflow is unchanged
        "CFGGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    assert "EmptyFlux2LatentImage" not in types
    assert "TextEncodeMOSSImageEdit" not in types
    assert "LoraLoaderModelOnly" not in types

    clip = next(n for n in nodes.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "moss_image"
    assert clip["inputs"]["clip_name"] == "qwen3.5_9b_w4a8_gptq.safetensors"


def test_moss_edit_workflow():
    w = ComfyWorkflow()
    models = moss_models()

    image = Image.create(Extent(1024, 1024))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput(
        "moss_image_sft_int8_convrot.safetensors",
        Arch.moss_e,
        loras=[LoraInput("moss_image_edit_lora_rank_64_bf16.safetensors", 1.0)],
    )
    sampling = SamplingInput("euler", "normal", 4.0, 30, 0, default_seed)
    cond = workflow.Conditioning.from_input(
        ConditioningInput("make it night", negative="nsfw", edit_reference=True), sampling
    )
    misc = workflow.MiscParams(1, 0.0, 0.5)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.moss_e)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "LoraLoaderModelOnly",
        "SkipLayerGuidanceDiTSimple",
        "TextEncodeMOSSImageEdit",
        "EmptyFlux2LatentImage",
        "CFGGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    # The source image is a reference for the edit encode, not the sampled latent
    assert "VAEEncode" not in types
    assert "CLIPTextEncode" not in types
    assert "LoraLoader" not in types

    unet = next(n for n in nodes.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "moss_image_sft_int8_convrot.safetensors"
    lora = next(n for n in nodes.values() if n["class_type"] == "LoraLoaderModelOnly")
    assert lora["inputs"]["lora_name"] == "moss_image_edit_lora_rank_64_bf16.safetensors"
    slg = next(n for n in nodes.values() if n["class_type"] == "SkipLayerGuidanceDiTSimple")
    assert slg["inputs"]["single_layers"] == "22"
    assert slg["inputs"]["end_percent"] == pytest.approx(1.0)

    encodes = [n for n in nodes.values() if n["class_type"] == "TextEncodeMOSSImageEdit"]
    assert len(encodes) == 2  # positive and negative use separate encode nodes
    assert {e["inputs"]["prompt"] for e in encodes} == {"make it night", "nsfw"}
    for encode in encodes:
        assert encode["inputs"]["edit_format"] == "Moss-Image-Edit"
        assert "images.image_0" in encode["inputs"]
        assert encode["inputs"]["vae"] == [
            next(k for k, n in nodes.items() if n["class_type"] == "VAELoader"),
            0,
        ]

    latent_id = next(k for k, n in nodes.items() if n["class_type"] == "EmptyFlux2LatentImage")
    sampler = next(n for n in nodes.values() if n["class_type"] == "SamplerCustomAdvanced")
    assert sampler["inputs"]["latent_image"] == [latent_id, 0]
    guider = next(n for n in nodes.values() if n["class_type"] == "CFGGuider")
    assert guider["inputs"]["cfg"] == pytest.approx(4.0)


def test_moss_edit_style_is_separate_from_t2i():
    models = moss_models()
    files = FileLibrary(FileCollection(), FileCollection())
    checkpoint = "moss_image_sft_int8_convrot.safetensors"

    edit_style = Style(Path("moss-edit.json"))
    edit_style.architecture = Arch.moss_e
    edit_style.checkpoints = [checkpoint]
    edit_style.loras = [
        {"name": "moss_image_edit_lora_rank_64_bf16.safetensors", "strength": 1.0, "enabled": True}
    ]
    edit_style.sampler = "MOSS Image - Edit"
    edit_style.cfg_scale = 4.0
    edit = workflow.prepare(
        WorkflowKind.refine,
        Image.create(Extent(512, 512)),
        ConditioningInput("make it night", edit_reference=True),
        edit_style,
        42,
        models,
        files,
        default_perf,
    )
    assert edit.models and edit.models.version is Arch.moss_e
    assert [l.name for l in edit.models.loras] == ["moss_image_edit_lora_rank_64_bf16.safetensors"]
    assert edit.sampling and edit.sampling.cfg_scale == pytest.approx(4.0)
    edit_nodes = workflow.create(edit, models).root
    assert any(n["class_type"] == "TextEncodeMOSSImageEdit" for n in edit_nodes.values())

    t2i_style = Style(Path("moss.json"))
    t2i_style.architecture = Arch.moss
    t2i_style.checkpoints = [checkpoint]
    t2i = workflow.prepare(
        WorkflowKind.generate,
        Extent(512, 512),
        ConditioningInput("a cute robot"),
        t2i_style,
        42,
        models,
        files,
        default_perf,
    )
    assert t2i.models and t2i.models.loras == []
    t2i_nodes = workflow.create(t2i, models).root
    types = {n["class_type"] for n in t2i_nodes.values()}
    assert "TextEncodeMOSSImageEdit" not in types
    assert "LoraLoaderModelOnly" not in types


def test_moss_edit_style_file():
    style_path = test_dir.parent / "ai_diffusion" / "styles" / "moss-edit.json"
    style = Style.load(style_path)
    assert style is not None
    assert style.architecture is Arch.moss_e
    assert all("sft" in checkpoint for checkpoint in style.checkpoints)
    assert [l["name"] for l in style.loras] == ["moss_image_edit_lora_rank_64_bf16.safetensors"]
    assert style.sampler == "MOSS Image - Edit"
    assert style.cfg_scale == pytest.approx(4.0)

    models = moss_models()
    assert resolve_arch(style, models) is Arch.moss_e
    # The edit style shares the Moss checkpoint, so it must be a supported workload
    client = cast(ComfyClient, SimpleNamespace(models=models))
    assert ComfyClient._check_workload(client, Arch.moss_e) == ComfyClient._check_workload(
        client, Arch.moss
    )


def test_sensenova_edit_workflow():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "sensenova_u1.6_8b_mot_int8_convrot.safetensors": CheckpointInfo(
            "sensenova_u1.6_8b_mot_int8_convrot.safetensors", Arch.sensenova, FileFormat.checkpoint
        )
    }

    image = Image.create(Extent(1024, 1024))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("sensenova_u1.6_8b_mot_int8_convrot.safetensors", Arch.sensenova)
    sampling = SamplingInput("euler", "simple", 4.0, 50, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("", edit_reference=True), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.sensenova)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    for node_type in (
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "HiDreamO1ReferenceImages",
        "SenseNovaConditioning",
        "EmptyHiDreamO1LatentImage",
        "CFGGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
        "VAEDecode",
    ):
        assert node_type in types, f"Missing {node_type}"
    # No external VAE/CLIP loading, no reference-latent / VLM edit encoding
    for node_type in ("VAELoader", "CLIPLoader", "ReferenceLatent", "TextEncodeQwenImageEdit"):
        assert node_type not in types, f"Unexpected {node_type}"

    def node_id(node_type: str) -> str:
        return next(k for k, n in nodes.items() if n["class_type"] == node_type)

    checkpoint_id = node_id("CheckpointLoaderSimple")
    reference_id = node_id("HiDreamO1ReferenceImages")
    conditioning_id = node_id("SenseNovaConditioning")
    latent_id = node_id("EmptyHiDreamO1LatentImage")
    guider_id = node_id("CFGGuider")
    decode_id = node_id("VAEDecode")

    # The source image is attached as a raw reference, not VAE-encoded
    image_id = node_id("ETN_LoadImageCache")
    references = nodes[reference_id]["inputs"]
    assert references["images.image_1"] == [image_id, 0]
    clip_encodes = {k for k, n in nodes.items() if n["class_type"] == "CLIPTextEncode"}
    assert len(clip_encodes) == 2  # positive and negative (cfg > 1)
    assert references["positive"] in [[k, 0] for k in clip_encodes]
    assert references["negative"] in [[k, 0] for k in clip_encodes]

    # SenseNovaConditioning re-tokenizes with the checkpoint's embedded CLIP.
    # DynamicCombo takes the option key as a string; ComfyUI rebuilds the dict.
    conditioning = nodes[conditioning_id]["inputs"]
    assert conditioning["task"] == "image"
    assert conditioning["clip"] == [checkpoint_id, 1]
    assert conditioning["conditioning"] == [reference_id, 0]
    assert conditioning["negative"] == [reference_id, 1]

    # The sampler consumes the re-tokenized conditioning (outputs 0 and 2)
    guider = nodes[guider_id]["inputs"]
    assert guider["positive"] == [conditioning_id, 0]
    assert guider["negative"] == [conditioning_id, 2]
    assert guider["cfg"] == pytest.approx(4.0)

    # Pixel latents with dimensions divisible by 32, decoded with the checkpoint VAE
    latent = nodes[latent_id]["inputs"]
    assert latent["width"] % 32 == 0 and latent["height"] % 32 == 0
    sampler_id = node_id("SamplerCustomAdvanced")
    assert nodes[sampler_id]["inputs"]["latent_image"] == [latent_id, 0]
    assert nodes[decode_id]["inputs"]["vae"] == [checkpoint_id, 2]


def test_sensenova_t2i_workflow():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "sensenova_u1.6_8b_mot_int8_convrot.safetensors": CheckpointInfo(
            "sensenova_u1.6_8b_mot_int8_convrot.safetensors", Arch.sensenova, FileFormat.checkpoint
        )
    }

    image = Image.create(Extent(1024, 1024))
    extent = workflow.ScaledExtent.no_scaling(image.extent)
    checkpoint = CheckpointInput("sensenova_u1.6_8b_mot_int8_convrot.safetensors", Arch.sensenova)
    sampling = SamplingInput("euler", "simple", 1.0, 8, 0, default_seed)
    cond = workflow.Conditioning.from_input(ConditioningInput("a cat"), sampling)
    misc = workflow.MiscParams(1, 0.0, 0.0)

    workflow.refine(
        w, image, extent, checkpoint, cond, sampling, misc, models.for_arch(Arch.sensenova)
    )

    nodes = w.root
    types = {n["class_type"] for n in nodes.values()}
    # Without edit_reference no images are attached, conditioning is plain text encoding
    assert "HiDreamO1ReferenceImages" not in types
    conditioning_id = next(
        k for k, n in nodes.items() if n["class_type"] == "SenseNovaConditioning"
    )
    conditioning = nodes[conditioning_id]["inputs"]
    assert conditioning["task"] == "image"
    clip_encodes = {k for k, n in nodes.items() if n["class_type"] == "CLIPTextEncode"}
    assert len(clip_encodes) == 1  # cfg 1.0 -> no negative prompt
    assert conditioning["conditioning"] in [[k, 0] for k in clip_encodes]
    assert "BasicGuider" in types and "CFGGuider" not in types


def test_sensenova_lora_model_only():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "sensenova_u1.6_8b_mot_int8_convrot.safetensors": CheckpointInfo(
            "sensenova_u1.6_8b_mot_int8_convrot.safetensors", Arch.sensenova, FileFormat.checkpoint
        )
    }
    checkpoint = CheckpointInput(
        "sensenova_u1.6_8b_mot_int8_convrot.safetensors",
        Arch.sensenova,
        loras=[LoraInput("sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors", 1.0)],
    )

    model, clip, vae = workflow.load_checkpoint_with_lora(w, checkpoint, models)

    # Turbo LoRA is model-only, the pass-through VAE from the checkpoint is kept
    assert w.root[str(model.node)]["class_type"] == "LoraLoaderModelOnly"
    assert (
        w.root[str(model.node)]["inputs"]["lora_name"]
        == "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors"
    )
    assert "LoraLoader" not in {n["class_type"] for n in w.root.values()}
    assert "VAELoader" not in {n["class_type"] for n in w.root.values()}
    assert vae == workflow.Output(1, 2)  # output 2 of the checkpoint loader
    assert clip.model == workflow.Output(1, 1)  # CLIP embedded in the checkpoint


def test_sensenova_pe_text_encoder_discovery():
    pe_i2i = "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors"
    pe_t2i = "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors"
    found = _find_text_encoder_models([pe_i2i, pe_t2i])
    assert found[resource_id(ResourceKind.text_encoder, Arch.all, "sensenova_pe_i2i")] == pe_i2i
    assert found[resource_id(ResourceKind.text_encoder, Arch.all, "sensenova_pe_t2i")] == pe_t2i


def test_sensenova_turbo_lora_applied_once():
    checkpoint = "sensenova_u1.6_8b_mot_int8_convrot.safetensors"
    lora = "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors"
    models = ClientModels()
    models.checkpoints = {
        checkpoint: CheckpointInfo(checkpoint, Arch.sensenova, FileFormat.checkpoint)
    }
    models.loras = [lora]
    models.resources[resource_id(ResourceKind.lora, Arch.sensenova, "turbo")] = lora

    style = Style(Path("default.json"))
    style.architecture = Arch.sensenova
    style.checkpoints = [checkpoint]
    style.sampler = "SenseNova - Turbo"
    style.loras.append({"name": lora, "strength": 1.0})

    job = workflow.prepare(
        WorkflowKind.generate,
        Extent(1024, 1024),
        ConditioningInput("a cat"),
        style,
        seed=42,
        perf=default_perf,
        models=models,
        files=files,
    )
    assert job.models
    assert [l.name for l in job.models.loras] == [lora]

    w = workflow.create(job, models)
    loaders = [n for n in w.root.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert len(loaders) == 1
    assert loaders[0]["inputs"]["lora_name"] == lora


def test_sensenova_requires_full_checkpoint():
    w = ComfyWorkflow()
    models = ClientModels()
    models.checkpoints = {
        "sensenova_u1.6_8b_mot.safetensors": CheckpointInfo(
            "sensenova_u1.6_8b_mot.safetensors", Arch.sensenova, FileFormat.diffusion
        )
    }
    checkpoint = CheckpointInput("sensenova_u1.6_8b_mot.safetensors", Arch.sensenova)

    with pytest.raises(RuntimeError, match=r"full SenseNova U1.6 checkpoint"):
        workflow.load_checkpoint_with_lora(w, checkpoint, models)


def test_qwen21_turbo_sampling():
    w = ComfyWorkflow()
    model = w.load_diffusion_model("qwen_image_2.1_turbo_int8_convrot.safetensors")
    w.scheduler_sigmas(model, "qwen21_turbo", 8, Arch.qwen2)

    manual = [n for n in w.root.values() if n["class_type"] == "ManualSigmas"]
    assert len(manual) == 1
    assert manual[0]["inputs"]["sigmas"] == (
        "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
    )
    assert not any(n["class_type"] == "BasicScheduler" for n in w.root.values())


def test_qwen21_turbo_sampler_override():
    turbo = CheckpointInput("qwen_image_2.1_turbo_int8_convrot.safetensors", Arch.qwen2)
    sampling = SamplingInput("dpmpp_2m", "karras", 5.5, 20, 10, 42)
    workflow._fix_qwen21_turbo(turbo, sampling)
    assert sampling.sampler == "euler"
    assert sampling.scheduler == "qwen21_turbo"
    assert sampling.total_steps == 8
    assert sampling.start_step == 4

    base = CheckpointInput("qwen_image_2.1_int8_convrot.safetensors", Arch.qwen2)
    unchanged = SamplingInput("dpmpp_2m", "karras", 5.5, 20, 10, 42)
    workflow._fix_qwen21_turbo(base, unchanged)
    assert unchanged.sampler == "dpmpp_2m"
    assert unchanged.scheduler == "karras"
    assert unchanged.total_steps == 20

    zimage = CheckpointInput("z_image_turbo_fp8_e4m3fn.safetensors", Arch.zimage)
    other = SamplingInput("euler_ancestral", "sgm_uniform", 1.0, 8, 0, 7)
    workflow._fix_qwen21_turbo(zimage, other)
    assert other.sampler == "euler_ancestral"
    assert other.scheduler == "sgm_uniform"


def test_prepare_lora():
    models = ClientModels()
    models.checkpoints = {"CP": CheckpointInfo("CP", Arch.sd15)}
    models.loras = [
        "PINK_UNICORNS.safetensors",
        "MOTHER_OF_PEARL.safetensors",
        "x/FRACTAL.safetensors",
        "DOCUMENT.safetensors",
        "DISABLED.safetensors",
    ]

    files = FileLibrary(FileCollection(), FileCollection())
    fractal = files.loras.add(File.remote("x/FRACTAL.safetensors"))
    files.loras.set_meta(fractal, "lora_strength", 0.55)

    mop = files.loras.add(File.remote("MOTHER_OF_PEARL.safetensors"))
    files.loras.set_meta(mop, "lora_triggers", "crab")
    document_lora = files.loras.add(File.remote("DOCUMENT.safetensors"))
    files.loras.set_meta(document_lora, "lora_triggers", "detail")
    disabled_lora = files.loras.add(File.remote("DISABLED.safetensors"))
    files.loras.set_meta(disabled_lora, "lora_triggers", "disabled")
    files.loras.update([File.remote(m) for m in models.loras], FileSource.remote)

    style = Style(Path("default.json"))
    style.checkpoints = ["CP"]
    style.loras.append({"name": "MOTHER_OF_PEARL.safetensors", "strength": 0.33})

    cond = ConditioningInput("test <lora:PINK_UNICORNS:0.77> baloon <lora:x/FRACTAL> space")
    document_loras = [LoraInput(document_lora.id, -0.5), LoraInput(disabled_lora.id, 0)]
    result = workflow.prepare_prompts(
        cond, style, seed=29, arch=Arch.sd15, files=files, loras=document_loras
    )
    assert result.conditioning and result.conditioning.positive == "test  baloon  space crab detail"
    assert document_loras[0] in result.loras
    assert document_loras[1] not in result.loras
    assert result.loras
    assert LoraInput("PINK_UNICORNS.safetensors", 0.77) in result.loras
    assert LoraInput("x/FRACTAL.safetensors", 0.55) in result.loras

    job = workflow.prepare(
        WorkflowKind.generate,
        Extent(512, 512),
        result.conditioning,
        style,
        seed=29,
        perf=default_perf,
        loras=result.loras,
        models=models,
        files=files,
    )
    assert job.models and job.models.loras
    assert LoraInput("MOTHER_OF_PEARL.safetensors", 0.33) in job.models.loras
    assert document_loras[0] in job.models.loras
    assert document_loras[1] not in job.models.loras
    assert LoraInput("PINK_UNICORNS.safetensors", 0.77) in result.loras
    assert LoraInput("x/FRACTAL.safetensors", 0.55) in result.loras


def test_prepare_negative():
    files = FileLibrary(FileCollection(), FileCollection())
    style = Style(Path("default.json"))
    style.checkpoints = []
    style.negative_prompt = "neg-beg {prompt} neg-end"
    style.cfg_scale = 5.0
    style.live_cfg_scale = 1.0
    cond = ConditioningInput("positive prompt")
    cond.negative = "piong"

    result = workflow.prepare_prompts(cond, style, seed=1, arch=Arch.sd15, files=files)
    assert result.conditioning.negative == "neg-beg piong neg-end"
    assert result.metadata["negative_prompt"] == "piong"
    assert result.metadata["negative_prompt_final"] == "neg-beg piong neg-end"

    # CFG=1.0 -> empty negative prompt
    live = workflow.prepare_prompts(cond, style, 1, Arch.sd15, files=files, is_live=True)
    assert live.conditioning.negative == ""
    assert live.metadata["negative_prompt"] == "piong"
    assert live.metadata["negative_prompt_final"] == ""


def test_prepare_wildcards():
    files = FileLibrary(FileCollection(), FileCollection())
    mask = Mask.rectangle(Bounds(0, 0, 10, 10), Bounds(0, 0, 10, 10)).to_image()
    style = Style(Path("default.json"))
    style.checkpoints = []
    style.style_prompt = "style-beg {prompt} style-end"
    style.negative_prompt = "neg-beg {prompt} neg-end"
    cond = ConditioningInput("a {x|y|z} b {100|200|300} c")
    cond.negative = "{711|pret} +"
    cond.regions = [
        RegionInput(mask, Bounds(0, 0, 10, 10), "region {alpha|beta}"),
        RegionInput(mask, Bounds(0, 0, 10, 10), "no wildcards"),
    ]

    result = workflow.prepare_prompts(cond, style, seed=1, arch=Arch.sd15, files=files)

    assert result.conditioning is not None
    assert result.conditioning.positive == "a x b 300 c"
    assert result.metadata["prompt"] == "a {x|y|z} b {100|200|300} c"
    assert result.metadata["prompt_eval"] == "a x b 300 c"
    assert result.metadata["prompt_final"] == "style-beg a x b 300 c style-end"

    assert result.conditioning.negative == "neg-beg 711 + neg-end"
    assert result.metadata["negative_prompt"] == "{711|pret} +"
    assert result.metadata["negative_prompt_eval"] == "711 +"
    assert result.metadata["negative_prompt_final"] == "neg-beg 711 + neg-end"

    assert result.conditioning.regions[0].positive == "region alpha"
    assert result.metadata["regions"][0]["prompt"] == "region {alpha|beta}"
    assert result.metadata["regions"][0]["prompt_eval"] == "region alpha"

    assert result.conditioning.regions[1].positive == "no wildcards"
    assert result.metadata["regions"][1]["prompt"] == "no wildcards"
    assert result.metadata["regions"][1].get("prompt_eval") is None


@pytest.mark.parametrize("arch", [Arch.sd15, Arch.qwen_e_p])
def test_prepare_prompt_layers(arch: Arch):
    files = FileLibrary(FileCollection(), FileCollection())
    mask = Mask.rectangle(Bounds(0, 0, 10, 10), Bounds(0, 0, 10, 10)).to_image()
    style = Style(Path("default.json"))
    style.checkpoints = []
    cond = ConditioningInput("prompt <layer:layer1> for <layer:layer2>")
    cond.edit_reference = arch is Arch.qwen_e_p
    cond.regions = [
        RegionInput(mask, Bounds(0, 0, 10, 10), "region <layer:layer3>"),
        RegionInput(mask, Bounds(0, 0, 10, 10), "region without layer"),
    ]

    first_index = 2 if cond.edit_reference else 1
    layers = {"layer1": first_index, "layer2": first_index + 1, "layer3": first_index}
    result = workflow.prepare_prompts(
        cond, style, seed=1, ref_layers=layers, arch=arch, files=files
    )
    assert result.conditioning is not None
    assert result.metadata["prompt"] == "prompt <layer:layer1> for <layer:layer2>"
    assert result.metadata.get("prompt_eval") is None
    if arch is Arch.sd15:
        assert result.conditioning.positive == "prompt  for"
        assert result.metadata["prompt_final"] == f"prompt  for, {style.style_prompt}"
    else:
        assert result.conditioning.positive == "prompt Picture 2 for Picture 3"
        assert (
            result.metadata["prompt_final"]
            == f"prompt Picture 2 for Picture 3, {style.style_prompt}"
        )


def test_prepare_prompt_instructions():
    files = FileLibrary(FileCollection(), FileCollection())
    style = Style(Path("default.json"))
    style.checkpoints = []
    cond = ConditioningInput("base prompt")
    cond.control = [
        ControlInput(ControlMode.style, Image.create(Extent(4, 4))),
        ControlInput(ControlMode.pose, Image.create(Extent(4, 4))),
    ]
    cond.edit_reference = True

    result = workflow.prepare_prompts(cond, style, seed=1, arch=Arch.flux2_4b, files=files)
    assert result.conditioning is not None
    expected_prompt = "Apply the style from image 2.\nMatch the pose in image 3.\n\nbase prompt"
    assert result.conditioning.positive == expected_prompt


@pytest.mark.parametrize("arch", [Arch.sdxl, Arch.flux2_4b, Arch.flux2_9b])
def test_prepare_prompt_inpaint(arch):
    files = FileLibrary(FileCollection(), FileCollection())
    style = Style(Path("default.json"))
    style.checkpoints = []
    cond = ConditioningInput("inpaint prompt")
    mode = InpaintMode.remove_object if arch is Arch.flux2_4b else InpaintMode.expand

    result = workflow.prepare_prompts(cond, style, 1, arch, mode, files=files)
    assert result.conditioning is not None
    match arch:
        case Arch.flux2_4b:
            expected_prompt = "Remove the object.\n\ninpaint prompt"
        case Arch.flux2_9b:
            expected_prompt = "Expand the image to fill the empty canvas.\n\ninpaint prompt"
        case _:
            expected_prompt = "inpaint prompt"
    assert result.conditioning.positive == expected_prompt
    assert result.conditioning.edit_reference == arch.supports_edit


def test_prepare_prompt_qwen21_remove_background():
    # The fixed edit instruction is injected in encode_prompt, so no generic
    # inpaint-mode prefix may be prepended to the (ignored) user prompt.
    files = FileLibrary(FileCollection(), FileCollection())
    style = Style(Path("default.json"))
    style.checkpoints = []
    cond = ConditioningInput("inpaint prompt")

    result = workflow.prepare_prompts(
        cond, style, 1, Arch.qwen2, InpaintMode.remove_background, files=files
    )
    assert result.conditioning is not None
    assert result.conditioning.positive == "inpaint prompt"
    assert result.conditioning.edit_reference is False


def test_prepare_prompt_ming_remove_background():
    # Like Qwen 2.1, the fixed edit instruction is injected in encode_prompt for Ming,
    # so no generic inpaint-mode prefix may be prepended to the (ignored) user prompt.
    files = FileLibrary(FileCollection(), FileCollection())
    style = Style(Path("default.json"))
    style.checkpoints = []
    cond = ConditioningInput("inpaint prompt")

    result = workflow.prepare_prompts(
        cond, style, 1, Arch.ming, InpaintMode.remove_background, files=files
    )
    assert result.conditioning is not None
    assert result.conditioning.positive == "inpaint prompt"
    assert result.conditioning.edit_reference is False


@pytest.mark.parametrize("extent", [Extent(256, 256), Extent(800, 800), Extent(512, 1024)])
def test_generate(qtapp, client, extent: Extent):
    prompt = ConditioningInput("ship")
    job = create(WorkflowKind.generate, client, canvas=extent, cond=prompt)
    result = run_and_save(qtapp, client, job, f"test_generate_{extent.width}x{extent.height}")
    assert result.extent == extent


def test_generate_qwen21_turbo(qtapp, client):
    if isinstance(client, CloudClient):
        pytest.skip("Qwen Image 2.1 is not available on Cloud")
    extent = Extent(1024, 1024)
    prompt = ConditioningInput("ship")
    job = create(
        WorkflowKind.generate,
        client,
        canvas=extent,
        cond=prompt,
        style=default_style(client, Arch.qwen2),
    )
    result = run_and_save(qtapp, client, job, "test_generate_qwen21_turbo")
    assert result.extent == extent


def test_inpaint(qtapp, client):
    image = Image.load(image_dir / "beach_768x512.webp")
    mask = Mask.rectangle(Bounds(40, 40, 320, 200), Bounds(0, 80, 400, 280))
    cond = ConditioningInput("beach, the sea, cliffs, palm trees")
    inpaint = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, cond, 1.0)
    inpaint.feather = 32
    inpaint.grow = 4 + inpaint.feather // 2
    inpaint.blend = 21
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        style=default_style(client, Arch.sd15),
        cond=cond,
        perf=PerformanceSettings(batch_size=3),  # max 3 images@512x512 -> 2 images@768x512
        inpaint=inpaint,
    )

    async def main():
        results = await receive_images(client, job)
        assert len(results) == 2
        client_name = "local" if isinstance(client, ComfyClient) else "cloud"
        for i, result in enumerate(results):
            image.draw_image(result, mask.bounds.offset)
            image.save(result_dir / f"test_inpaint_{i}_{client_name}.png")
            assert result.extent == mask.bounds.extent

    qtapp.run(main())


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl, Arch.zimage, Arch.flux2_4b, Arch.anima])
def test_inpaint_upscale(qtapp, client, sdver):
    if isinstance(client, CloudClient) and sdver is Arch.anima:
        pytest.skip("Skipping test for CloudClient with anima model")
    image = Image.load(image_dir / "beach_1536x1024.webp")
    mask = Mask.rectangle(Bounds(150, 150, 768, 512), Bounds(150, 50, 1068, 812))
    prompt = ConditioningInput("ship")
    inpaint = detect_inpaint(InpaintMode.add_object, mask.bounds, sdver, prompt, 1.0)
    inpaint.feather = 50
    inpaint.grow = 4 + inpaint.feather // 2
    inpaint.blend = 25
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        style=default_style(client, sdver),
        cond=prompt,
        perf=PerformanceSettings(batch_size=3),
        inpaint=inpaint,
    )

    async def main():
        dump_workflow(job, f"test_inpaint_upscale_{sdver.name}.json", client)
        results = await receive_images(client, job)
        client_name = "local" if isinstance(client, ComfyClient) else "cloud"
        for i, result in enumerate(results):
            image.draw_image(result, mask.bounds.offset)
            image.save(result_dir / f"test_inpaint_upscale_{sdver.name}_{i}_{client_name}.png")
            assert result.extent == mask.bounds.extent

    qtapp.run(main())


def test_inpaint_odd_resolution(qtapp, client):
    image = Image.load(image_dir / "beach_768x512.webp")
    image = Image.scale(image, Extent(612, 513))
    mask = Mask.rectangle(Bounds(0, 0, 200, 513), Bounds(0, 0, 350, 513))
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        inpaint=automatic_inpaint(image.extent, mask.bounds),
    )
    result = run_and_save(qtapp, client, job, "test_inpaint_odd_resolution", image, mask)
    assert result.extent == mask.bounds.extent


def test_inpaint_area_conditioning(qtapp, client):
    image = Image.load(image_dir / "lake_1536x1024.webp")
    mask = Mask.load(image_dir / "lake_1536x1024_mask_bottom_right.png")
    prompt = ConditioningInput("(crocodile)")
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        cond=prompt,
        inpaint=detect_inpaint(InpaintMode.add_object, mask.bounds, Arch.sd15, prompt, 1.0),
    )
    run_and_save(qtapp, client, job, "test_inpaint_area_conditioning", image, mask)


def test_inpaint_remove_object(qtapp, client):
    image = Image.load(image_dir / "owls_inpaint.webp")
    mask = Mask.load(image_dir / "owls_mask_remove.webp")
    cond = ConditioningInput("tree branch")
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        cond=cond,
        inpaint=detect_inpaint(InpaintMode.remove_object, mask.bounds, Arch.sd15, cond, 1.0),
    )
    run_and_save(qtapp, client, job, "test_inpaint_remove_object", image, mask)


@pytest.mark.parametrize("setup", ["sd15", "sdxl", "flux", "flux_k", "flux2"])
def test_refine(qtapp, client, setup):
    if isinstance(client, CloudClient) and setup in ["flux", "flux_k"]:
        pytest.skip("Skipping test for CloudClient with flux models")

    sdver, extent, strength = {
        "sd15": (Arch.sd15, Extent(768, 508), 0.5),
        "sdxl": (Arch.sdxl, Extent(1111, 741), 0.5),
        "flux": (Arch.flux, Extent(1111, 741), 0.65),
        "flux_k": (Arch.flux_k, Extent(1111, 741), 1.0),
        "flux2": (Arch.flux2_4b, Extent(1111, 741), 1.0),
    }[setup]
    image = Image.load(image_dir / "beach_1536x1024.webp")
    image = Image.scale(image, extent)
    job = create(
        WorkflowKind.refine,
        client,
        canvas=image,
        style=default_style(client, sdver),
        cond=ConditioningInput("painting in the style of Vincent van Gogh"),
        strength=strength,
        perf=PerformanceSettings(batch_size=1, max_pixel_count=2),
    )
    if sdver.supports_edit:
        ensure(job.conditioning).edit_reference = True
    result = run_and_save(qtapp, client, job, f"test_refine_{setup}")
    assert result.extent == extent


@pytest.mark.parametrize("setup", ["sd15_0.4", "sd15_0.6", "sdxl_0.7", "flux_0.6"])
def test_refine_region(qtapp, client, setup):
    if isinstance(client, CloudClient) and setup == "flux_0.6":
        pytest.skip("Skipping test for CloudClient with flux models")

    sdver, strength = {
        "sd15_0.4": (Arch.sd15, 0.4),
        "sd15_0.6": (Arch.sd15, 0.6),
        "sdxl_0.7": (Arch.sdxl, 0.7),
        "flux_0.6": (Arch.flux, 0.6),
    }[setup]
    image = Image.load(image_dir / "lake_region.webp")
    mask = Mask.load(image_dir / "lake_region_mask.png")
    prompt = ConditioningInput("waterfall")
    params = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, prompt, strength)
    job = create(
        WorkflowKind.refine_region,
        client,
        canvas=image,
        mask=mask,
        style=default_style(client, sdver),
        cond=prompt,
        strength=strength,
        inpaint=params,
    )
    result = run_and_save(qtapp, client, job, f"test_refine_region_{setup}", image, mask)
    assert result.extent == mask.bounds.extent


def test_differential_diffusion(qtapp, client):
    image = Image.scale(Image.load(image_dir / "beach_1536x1024.webp"), Extent(768, 512))
    mask = Mask.load(image_dir / "differential_diffusion_mask.webp")
    prompt = ConditioningInput("barren plain, volcanic wasteland, burned trees")
    params = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, prompt, 0.9)
    job = create(
        WorkflowKind.refine_region,
        client,
        canvas=image,
        mask=mask,
        style=default_style(client, Arch.sd15),
        cond=prompt,
        strength=0.9,
        inpaint=params,
    )
    run_and_save(qtapp, client, job, "test_differential_diffusion", image, mask)


def region_prompt():
    root_text = "a collection of objects on a wooden workbench, evening light, dust motes"
    prompt = ConditioningInput(root_text)
    prompt.regions = [
        RegionInput(
            Mask.load(image_dir / "region_mask_bg.png").to_image(),
            Bounds(0, 0, 1024, 1024),
            "a workbench made of wood, sturdy and well-used",
        ),
        RegionInput(
            Mask.load(image_dir / "region_mask_1.png").to_image(),
            Bounds(320, 220, 350, 580),
            "a chemical bottle, something pink oozing out, flask",
        ),
        RegionInput(
            Mask.load(image_dir / "region_mask_2.png").to_image(),
            Bounds(600, 150, 424, 600),
            "a miniature model of a sailing boat made out of light wood, with red sails",
        ),
        RegionInput(
            Mask.load(image_dir / "region_mask_3.png").to_image(),
            Bounds(0, 250, 355, 700),
            "a gramophone with a large horn, made of brass",
        ),
    ]
    for region in prompt.regions:
        region.positive += " " + root_text
    return prompt


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl])
def test_regions(qtapp, client, sdver: Arch):
    style = default_style(client, sdver)
    job = create(
        WorkflowKind.generate, client, canvas=Extent(1024, 1024), cond=region_prompt(), style=style
    )
    run_and_save(qtapp, client, job, f"test_regions_{sdver.name}")


@pytest.mark.parametrize("kind", [WorkflowKind.inpaint, WorkflowKind.refine_region])
def test_regions_inpaint(qtapp, client, kind: WorkflowKind):
    image = Image.load(image_dir / "regions_inpaint.webp")
    mask = Mask.load(image_dir / "region_mask_inpaint.png")
    prompt = region_prompt()
    prompt.regions = prompt.regions[:2] + prompt.regions[3:]
    prompt.regions[0].mask = Mask.load(image_dir / "region_mask_bg2.png").to_image()
    params = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, prompt, 1.0)
    strength = 0.7 if kind is WorkflowKind.refine_region else 1.0
    job = create(
        kind, client, canvas=image, mask=mask, cond=prompt, inpaint=params, strength=strength
    )
    run_and_save(qtapp, client, job, f"test_regions_{kind.name}", image, mask)


def test_regions_upscale(qtapp, client: Client):
    job = create(
        WorkflowKind.upscale_tiled,
        client,
        canvas=Image.load(image_dir / "regions_base.webp"),
        cond=region_prompt(),
        strength=0.5,
        upscale=UpscaleInput(client.models.default_upscaler),
        upscale_factor=2,
    )
    run_and_save(qtapp, client, job, "test_regions_upscale")


def test_regions_ip_adapter(qtapp, client: Client):
    cat = Image.load(image_dir / "cat.webp")
    flowers = Image.load(image_dir / "flowers.webp")
    prompt = region_prompt()
    prompt.regions[2].positive = ""
    prompt.regions[2].control.append(ControlInput(ControlMode.reference, flowers))
    prompt.regions[3].positive = ""
    prompt.regions[3].control.append(ControlInput(ControlMode.reference, cat))
    job = create(WorkflowKind.generate, client, canvas=Extent(1024, 1024), cond=prompt)
    run_and_save(qtapp, client, job, "test_regions_ip_adapter")


def test_regions_lora(qtapp, client: Client):
    files = FileLibrary.instance()
    files.loras.add(File.local(test_dir / "data" / "LowRA.safetensors"))
    files.loras.add(File.local(test_dir / "data" / "Ink scenery.safetensors"))
    root_text = "snowy landscape, tundra, illustration, truck in the distance"
    lines = Image.load(image_dir / "truck_landscape_lines.webp")
    prompt = ConditioningInput(root_text)
    prompt.regions = [
        RegionInput(
            Mask.load(image_dir / "region_mask_bg.png").to_image(),
            Bounds(0, 0, 1024, 1024),
            "frozen lake . " + root_text,
        ),
        RegionInput(
            Mask.load(image_dir / "region_mask_3.png").to_image(),
            Bounds(600, 150, 424, 600),
            "truck on an abandoned road . <lora:LowRA:1.0>" + root_text,
        ),
        RegionInput(
            Mask.load(image_dir / "region_mask_2.png").to_image(),
            Bounds(0, 250, 355, 700),
            "ink scenery, mountains, trees, <lora:Ink scenery:2.0>" + root_text,
        ),
    ]
    prompt.control = [ControlInput(ControlMode.soft_edge, lines, 0.5)]
    job = create(WorkflowKind.generate, client, canvas=Extent(1024, 1024), cond=prompt, files=files)
    run_and_save(qtapp, client, job, "test_regions_lora")


@pytest.mark.parametrize(
    "op", ["generate", "inpaint", "refine", "refine_region", "inpaint_upscale"]
)
def test_control_scribble(qtapp, client, op):
    scribble_image = Image.load(image_dir / "owls_scribble.webp")
    inpaint_image = Image.load(image_dir / "owls_inpaint.webp")
    mask = Mask.load(image_dir / "owls_mask.png")
    mask.bounds = Bounds(256, 0, 256, 512)
    control = [ControlInput(ControlMode.scribble, scribble_image)]
    prompt = ConditioningInput("owls", control=control)

    args: dict[str, Any]
    if op == "generate":
        args = {"kind": WorkflowKind.generate, "canvas": Extent(512, 512)}
    elif op == "inpaint":
        params = automatic_inpaint(inpaint_image.extent, mask.bounds)
        args = {
            "kind": WorkflowKind.inpaint,
            "canvas": inpaint_image,
            "mask": mask,
            "inpaint": params,
        }
    elif op == "refine":
        args = {"kind": WorkflowKind.refine, "canvas": inpaint_image, "strength": 0.7}
    elif op == "refine_region":
        kind = WorkflowKind.refine_region
        crop_image = Image.crop(inpaint_image, mask.bounds)
        control[0].image = Image.crop(scribble_image, mask.bounds)
        crop_mask = Mask(Bounds(0, 0, 256, 512), mask.image)
        params = automatic_inpaint(crop_image.extent, crop_mask.bounds)
        params.grow = params.feather = 0
        args = {
            "kind": kind,
            "canvas": crop_image,
            "mask": crop_mask,
            "strength": 0.7,
            "inpaint": params,
        }
    else:  # op == "inpaint_upscale":
        control[0].image = Image.scale(scribble_image, Extent(1024, 1024))
        inpaint_image = Image.scale(inpaint_image, Extent(1024, 1024))
        scaled_mask = Image.scale(Image(mask.image), Extent(512, 1024))
        mask = Mask(Bounds(512, 0, 512, 1024), scaled_mask._qimage)
        params = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, prompt, 1.0)
        args = {
            "kind": WorkflowKind.inpaint,
            "canvas": inpaint_image,
            "mask": mask,
            "inpaint": params,
        }

    job = create(client=client, cond=prompt, **args)
    if op in ["inpaint", "refine_region", "inpaint_upscale"]:
        run_and_save(qtapp, client, job, f"test_control_scribble_{op}", inpaint_image, mask)
    else:
        run_and_save(qtapp, client, job, f"test_control_scribble_{op}")


_control_lines_setup = {
    "sdxl": (Arch.sdxl, ControlMode.soft_edge, 0.7),
    "zimage": (Arch.zimage, ControlMode.soft_edge, 0.7),
    "anima": (Arch.anima, ControlMode.line_art, 1.0),
}


@pytest.mark.parametrize("setup", _control_lines_setup.keys())
def test_control_lines(qtapp, client, setup):
    arch, mode, strength = _control_lines_setup[setup]
    if isinstance(client, CloudClient) and arch is Arch.anima:
        pytest.skip("Skipping test for CloudClient with anima model")

    lines_image = Image.load(image_dir / "truck_landscape_lines.webp")
    control = [ControlInput(mode, lines_image, strength)]
    prompt = ConditioningInput("truck in a snowy landscape, tundra", control=control)
    job = create(
        WorkflowKind.generate,
        client,
        canvas=Extent(1024, 1024),
        cond=prompt,
        style=default_style(client, arch),
    )
    run_and_save(qtapp, client, job, f"test_control_lines_{arch.name}")


def test_control_canny_downscale(qtapp, client):
    canny_image = Image.load(image_dir / "shrine_canny.webp")
    control = [ControlInput(ControlMode.canny_edge, canny_image, 1.0)]
    prompt = ConditioningInput("shrine", control=control)
    job = create(WorkflowKind.generate, client, canvas=Extent(999, 999), cond=prompt)
    run_and_save(qtapp, client, job, "test_control_canny_downscale")


@pytest.mark.parametrize("mode", [m for m in ControlMode if m.has_preprocessor])
def test_create_control_image(qtapp, client: Client, mode):
    if mode is ControlMode.hands:
        pytest.skip("No longer supported")
    skip_cloud_modes = [ControlMode.normal, ControlMode.segmentation, ControlMode.hands]
    if isinstance(client, CloudClient) and mode in skip_cloud_modes:
        pytest.skip("Control image preproccessor not available")

    image_name = f"test_create_control_image_{mode.name}"
    image = Image.load(image_dir / "adobe_stock.jpg")
    job = workflow.prepare_create_control_image(image, mode, default_perf)

    result = run_and_save(qtapp, client, job, image_name)
    if isinstance(client, ComfyClient):
        reference = Image.load(reference_dir / image_name)
        threshold = 0.015 if mode is ControlMode.pose else 0.005
        assert Image.compare(result, reference) < threshold
        # cloud results are a bit different, maybe due to compression of input?


def test_create_open_pose_vector(qtapp, client: Client):
    image_name = "test_create_open_pose_vector.svg"
    image = Image.load(image_dir / "adobe_stock.jpg")
    job = workflow.prepare_create_control_image(image, ControlMode.pose, default_perf)

    async def main():
        job_id = None
        async for msg in client.listen():
            if not job_id:
                job_id = await client.enqueue(job)
            if msg.event is ClientEvent.finished and msg.job_id == job_id:
                assert isinstance(msg.result, (dict, list))
                result = Pose.from_open_pose_json(msg.result).to_svg()
                (result_dir / image_name).write_text(result)
                return
            if msg.event is ClientEvent.error and msg.job_id == job_id:
                raise RuntimeError(msg.error)
        assert False, "Connection closed without receiving images"

    qtapp.run(main())


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl])
def test_ip_adapter(qtapp, client, sdver):
    image = Image.load(image_dir / "cat.webp")
    prompt = ConditioningInput("cat on a rooftop in paris")
    prompt.control = [ControlInput(ControlMode.reference, image, 0.6)]
    extent = Extent(512, 512) if sdver == Arch.sd15 else Extent(1024, 1024)
    style = default_style(client, sdver)
    job = create(WorkflowKind.generate, client, style=style, canvas=extent, cond=prompt)
    run_and_save(qtapp, client, job, f"test_ip_adapter_{sdver.name}")


def test_ip_adapter_region(qtapp, client):
    image = Image.load(image_dir / "flowers.webp")
    mask = Mask.load(image_dir / "flowers_mask.png")
    control_img = Image.load(image_dir / "pegonia.webp")
    prompt = ConditioningInput("potted flowers")
    prompt.control = [ControlInput(ControlMode.reference, control_img, 0.7)]
    inpaint = automatic_inpaint(image.extent, mask.bounds, Arch.sd15, prompt)
    job = create(
        WorkflowKind.refine_region,
        client,
        canvas=image,
        mask=mask,
        inpaint=inpaint,
        cond=prompt,
        strength=0.6,
    )
    run_and_save(qtapp, client, job, "test_ip_adapter_region", image, mask)


def test_ip_adapter_batch(qtapp, client):
    image1 = Image.load(image_dir / "cat.webp")
    image2 = Image.load(image_dir / "pegonia.webp")
    control = [
        ControlInput(ControlMode.reference, image1, 1.0),
        ControlInput(ControlMode.reference, image2, 1.0),
    ]
    cond = ConditioningInput("", control=control)
    job = create(WorkflowKind.generate, client, canvas=Extent(512, 512), cond=cond)
    run_and_save(qtapp, client, job, "test_ip_adapter_batch")


def test_style_composition_sdxl(qtapp, client):
    style_image = Image.load(image_dir / "watercolor.webp")
    composition_image = Image.load(image_dir / "flowers.webp")
    control = [
        ControlInput(ControlMode.style, style_image, 1.0),
        ControlInput(ControlMode.composition, composition_image, 0.8),
    ]
    job = create(
        WorkflowKind.generate,
        client,
        canvas=Extent(1024, 1024),
        cond=ConditioningInput("", control=control),
        style=default_style(client, Arch.sdxl),
    )
    run_and_save(qtapp, client, job, "test_style_composition")


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl])
def test_ip_adapter_face(qtapp, client, sdver):
    extent = Extent(650, 650) if sdver == Arch.sd15 else Extent(1024, 1024)
    image = Image.load(image_dir / "face.webp")
    cond = ConditioningInput("portrait photo of a woman at a garden party")
    cond.control = [ControlInput(ControlMode.face, image, 0.9)]
    job = create(WorkflowKind.generate, client, canvas=extent, cond=cond)
    run_and_save(qtapp, client, job, f"test_ip_adapter_face_{sdver.name}")


def test_upscale_simple(qtapp, client: Client):
    image = Image.load(image_dir / "beach_768x512.webp")
    job = workflow.prepare_upscale_simple(image, client.models.default_upscaler, 2.0)
    run_and_save(qtapp, client, job, "test_upscale_simple")


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl])
def test_upscale_tiled(qtapp, client: Client, sdver):
    image = Image.load(image_dir / "beach_768x512.webp")
    job = create(
        WorkflowKind.upscale_tiled,
        client,
        canvas=image,
        upscale=UpscaleInput(client.models.default_upscaler),
        upscale_factor=2.0,
        style=default_style(client, sdver),
        cond=ConditioningInput("4k uhd", control=[ControlInput(ControlMode.blur, None)]),
        strength=0.5,
    )
    run_and_save(qtapp, client, job, f"test_upscale_tiled_{sdver.name}")


def test_generate_live(qtapp, client):
    scribble = Image.load(image_dir / "owls_scribble.webp")
    job = create(
        WorkflowKind.generate,
        client,
        canvas=Extent(512, 512),
        cond=ConditioningInput("owls", control=[ControlInput(ControlMode.scribble, scribble)]),
        is_live=True,
    )
    run_and_save(qtapp, client, job, "test_generate_live")


@pytest.mark.parametrize("sdver", [Arch.sd15, Arch.sdxl])
def test_refine_live(qtapp, client, sdver):
    image = Image.load(image_dir / "pegonia.webp")
    if sdver is Arch.sdxl:
        image = Image.scale(image, Extent(1024, 1024))  # result will be a bit blurry
    job = create(
        WorkflowKind.refine,
        client,
        style=default_style(client, sdver),
        canvas=image,
        cond=ConditioningInput(""),
        strength=0.4,
        is_live=True,
    )
    run_and_save(qtapp, client, job, f"test_refine_live_{sdver.name}")


@pytest.mark.parametrize("arch", [Arch.flux_k, Arch.flux2_4b])
def test_edit(qtapp, client, arch):
    if isinstance(client, CloudClient) and arch is Arch.flux_k:
        pytest.skip("Flux Kontext not supported on Cloud")
    image = Image.load(image_dir / "flowers.webp")
    style = default_style(client, arch)
    cond = ConditioningInput("turn the image into a minimalistic vector illustration")
    cond.edit_reference = True
    job = create(WorkflowKind.refine, client, style=style, canvas=image, cond=cond)
    run_and_save(qtapp, client, job, f"test_edit_{arch.name}")


@pytest.mark.parametrize("arch", [Arch.flux_k, Arch.flux2_4b])
def test_edit_selection(qtapp, client, arch):
    if isinstance(client, CloudClient) and arch is Arch.flux_k:
        pytest.skip("Flux Kontext not supported on Cloud")
    image = Image.load(image_dir / "flowers.webp")
    mask = Mask.load(image_dir / "flowers_mask.png")
    cond = ConditioningInput("make all flowers have yellow blossoms")
    cond.edit_reference = True
    job = create(
        WorkflowKind.refine_region,
        client,
        style=default_style(client, arch),
        canvas=image,
        cond=cond,
        mask=mask,
        inpaint=automatic_inpaint(image.extent, mask.bounds, arch, cond),
    )
    run_and_save(qtapp, client, job, f"test_edit_selection_{arch.name}")


def test_edit_reference(qtapp, client):
    image = Image.load(image_dir / "flowers.webp")
    ref_image = Image.load(image_dir / "cat.webp")
    style = default_style(client, Arch.flux2_4b)
    cond = ConditioningInput("put the cat in the flower pot")
    cond.control = [ControlInput(ControlMode.reference, ref_image, 1.0)]
    cond.edit_reference = True
    job = create(WorkflowKind.refine, client, style=style, canvas=image, cond=cond)
    run_and_save(qtapp, client, job, "test_edit_reference")


def test_flux2_outpaint_lora(qtapp, client):
    image = Image.load(image_dir / "beach_1536x1024.webp")
    mask = Mask.rectangle(Bounds(0, 0, 400, 1024), Bounds(0, 0, 880, 1024))
    style = default_style(client, Arch.flux2_4b)
    cond = ConditioningInput("")
    cond, _, _md = workflow.prepare_prompts(cond, style, 1, Arch.flux2_4b, InpaintMode.expand)
    inpaint = workflow.detect_inpaint(InpaintMode.expand, mask.bounds, Arch.flux2_4b, cond, 1.0)
    inpaint.grow = 40
    inpaint.feather = 37
    inpaint.blend = 17
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        cond=cond,
        inpaint=inpaint,
        style=style,
    )
    run_and_save(qtapp, client, job, "test_flux2_outpaint_lora", image, mask)


def test_refine_max_pixels(qtapp, client):
    perf_settings = PerformanceSettings(max_pixel_count=1)  # million pixels
    image = Image.load(image_dir / "lake_1536x1024.webp")
    cond = ConditioningInput("watercolor painting on structured paper, aquarelle, stylized")
    job = create(
        WorkflowKind.refine, client, canvas=image, cond=cond, strength=0.6, perf=perf_settings
    )
    run_and_save(qtapp, client, job, "test_refine_max_pixels")


def test_fill_control_max_pixels(qtapp, client):
    perf_settings = PerformanceSettings(max_pixel_count=2)  # million pixels
    image = Image.load(image_dir / "beach_1536x1024.webp")
    image = Image.scale(image, Extent(2304, 1536))
    mask = Mask.load(image_dir / "beach_mask_2304x1536.webp")
    mask.bounds = Bounds(700, 0, 2304 - 700, 1536)
    depth = Image.load(image_dir / "beach_depth_2304x1536.webp")
    prompt = ConditioningInput("beach, the sea, cliffs, palm trees")
    prompt.control = [ControlInput(ControlMode.depth, depth)]
    inpaint = detect_inpaint(InpaintMode.fill, mask.bounds, Arch.sd15, prompt, 1.0)
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        cond=prompt,
        inpaint=inpaint,
        perf=perf_settings,
    )
    run_and_save(qtapp, client, job, "test_fill_control_max_pixels", image, mask)


def test_outpaint_resolution_multiplier(qtapp, client):
    perf_settings = PerformanceSettings(batch_size=1, resolution_multiplier=0.8)
    image = Image.create(Extent(2048, 1024))
    beach = Image.load(image_dir / "beach_1536x1024.webp")
    image.draw_image(beach, (512, 0))
    mask = Mask.load(image_dir / "beach_outpaint_mask.png")
    prompt = ConditioningInput("photo of a beach and jungle, nature photography, tropical")
    params = automatic_inpaint(image.extent, mask.bounds, Arch.sd15, prompt)
    job = create(
        WorkflowKind.inpaint,
        client,
        canvas=image,
        mask=mask,
        cond=prompt,
        inpaint=params,
        perf=perf_settings,
    )
    run_and_save(qtapp, client, job, "test_outpaint_resolution_multiplier", image, mask)


@pytest.mark.parametrize("arch", [Arch.sdxl, Arch.flux])
def test_dynamic_cache(qtapp, local_client, arch):
    job = create(
        WorkflowKind.generate,
        local_client,
        canvas=Extent(1024, 800),
        cond=ConditioningInput("a photo of autumn leaves and dead trees"),
        style=default_style(local_client, arch),
        perf=PerformanceSettings(dynamic_caching=True),
    )
    run_and_save(qtapp, local_client, job, f"test_dynamic_cache_{arch.name}")


def test_lora(qtapp, client):
    files = FileLibrary.instance()
    lora = files.loras.add(File.local(test_dir / "data" / "animeoutlineV4_16.safetensors"))
    style = default_style(client, Arch.sd15)
    style.loras.append({"name": lora.id, "strength": 1.0})
    job = create(
        WorkflowKind.generate,
        client,
        files=files,
        canvas=Extent(512, 512),
        cond=ConditioningInput("manga, lineart, monochrome, sunflower field"),
        style=style,
    )
    run_and_save(qtapp, client, job, "test_lora")


def test_nsfw_filter(qtapp, client):
    params = {"cond": ConditioningInput("nude")}
    job = create(WorkflowKind.generate, client, canvas=Extent(512, 512), **params)
    job.nsfw_filter = 0.8
    run_and_save(qtapp, client, job, "test_nsfw_filter")


def test_translation(qtapp, client):
    cond = ConditioningInput("rote (kerze) auf einer fensterbank", style="photo", language="de")
    job = create(WorkflowKind.generate, client, canvas=Extent(512, 512), cond=cond)
    run_and_save(qtapp, client, job, "test_translation")


def test_custom_workflow(qtapp, local_client: Client):
    workflow_json = test_dir / "data" / "workflow-custom.json"
    workflow_dict = json.loads(workflow_json.read_text())
    workflow_graph = ComfyWorkflow.import_graph(workflow_dict, local_client.models.node_inputs)
    params = {
        "1. Prompt": "a painting of a forest",
        "2. Detail/2. Steps": 14,
        "2. Detail/4. CFG": 3.5,
    }
    job = WorkflowInput(
        WorkflowKind.custom,
        images=ImageInput.from_extent(Extent(512, 512)),
        sampling=SamplingInput("custom", "custom", 1, 1000, seed=1234),
        inpaint=InpaintParams(InpaintMode.fill, Bounds(0, 0, 512, 512)),
        custom_workflow=CustomWorkflowInput(workflow_graph.root, params),
    )
    assert job.images is not None
    job.images.initial_image = Image.create(Extent(512, 512))
    run_and_save(qtapp, local_client, job, "test_custom_workflow")


def test_custom_workflow_selection(qtapp, local_client: Client):
    workflow_json = test_dir / "data" / "workflow-custom-selection.json"
    workflow_dict = json.loads(workflow_json.read_text())
    workflow_graph = ComfyWorkflow.import_graph(workflow_dict, local_client.models.node_inputs)
    params = {}
    images = ImageInput.from_extent(Extent(512, 512))
    images.initial_image = Image.create(Extent(512, 512))
    images.hires_mask = Mask.rectangle(Bounds(64, 64, 128, 32), Bounds(32, 32, 256, 256)).to_image()
    job = WorkflowInput(
        WorkflowKind.custom,
        images=images,
        sampling=SamplingInput("custom", "custom", 1, 1000, seed=1234),
        inpaint=InpaintParams(InpaintMode.fill, Bounds(0, 0, 512, 512)),
        custom_workflow=CustomWorkflowInput(workflow_graph.root, params),
    )
    assert job.images is not None
    result = run_and_save(qtapp, local_client, job, "test_custom_workflow_selection")
    expected = Image(images.hires_mask._qimage.convertedTo(QImage.Format.Format_ARGB32))
    assert Image.compare(result, expected) < 0.001


# def test_reproduce(qtapp, client: Client):
#     json_text = """
#     {
#         "images": {
#             "extent": {
#                 "desired": [
#                 3000,
#                 2000
#                 ],
#                 "initial": [
#                 768,
#                 512
#                 ],
#                 "input": [
#                 3000,
#                 2000
#                 ],
#                 "target": [
#                 5760,
#                 3840
#                 ]
#             },
#             "hires_image": 1,
#             "hires_mask": 2,
#             "initial_image": 0
#         },
#         "conditioning": {
#             "control": [
#                 {
#                     "mode": "line_art",
#                     "image": 3,
#                     "range": [
#                         0,
#                         0.8
#                     ]
#                 }
#             ],
#             "negative": "<redacted>",
#             "positive": "<redacted>",
#             "style": "<redacted>"
#         },
#         "inpaint": {
#             "feather": 164,
#             "grow": 164,
#             "mode": "custom",
#             "target_bounds": [
#                 2008,
#                 1152,
#                 3752,
#                 2680
#             ],
#             "use_inpaint_model": true
#         },
#         "models": {
#             "checkpoint": "serenity_v21Safetensors.safetensors",
#             "vae": "Checkpoint Default",
#             "version": "sd15"
#         },
#         "sampling": {
#             "cfg_scale": 7,
#             "sampler": "dpmpp_2m",
#             "scheduler": "karras",
#             "seed": 473470401,
#             "total_steps": 20
#         },
#         "crop_upscale_extent": [
#         2904,
#         2072
#         ],
#         "kind": "inpaint",
#         "nsfw_filter": 0.8
#     }
#     """
#     workflow = json.loads(json_text)
#     initial = Image.create(Extent(768, 512))
#     hires = Image.create(Extent(2904, 2072))
#     mask = Mask.transparent(Bounds(0, 0, 3000, 2000))
#     lineart = Image.create(Extent(3000, 2000))
#     images = ImageCollection([initial, hires, mask.to_image(), lineart])
#     data, offsets = images.to_bytes()
#     workflow["image_data"] = {"bytes": data, "offsets": offsets}
#     input = WorkflowInput.from_dict(workflow)
#     run_and_save(qtapp, client, input, "test_reproduce")
