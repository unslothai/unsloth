// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using Unity.Pipeline.Commands;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

internal static class UnslothHostedScene
{
    private const string Folder = "Assets/UnslothChats";
    private static readonly Regex ScopePattern = new(@"\A[a-f0-9]{64}\z");
    private static readonly Regex NamePattern = new(@"\A[A-Za-z][A-Za-z0-9 _-]{0,47}\z");
    private static readonly Regex ColorPattern = new(@"\A#[a-fA-F0-9]{6}\z");
    private static readonly Dictionary<string, PrimitiveType> Primitives = new()
    {
        ["box"] = PrimitiveType.Cube, ["sphere"] = PrimitiveType.Sphere,
        ["cylinder"] = PrimitiveType.Cylinder, ["capsule"] = PrimitiveType.Capsule,
    };

    [Serializable]
    private sealed class MeshInput
    {
        public string name, kind, color;
        public float[] position, scale;
    }

    [Serializable]
    private sealed class ToolInput
    {
        public MeshInput[] meshes;
    }

    [CliCommand("unsloth", "chat_scene", "Inspect or add native meshes to a hosted Studio chat scene.")]
    public static ExitCode ChatScene(CommandContext context, string action, string scope, string payload)
    {
        if (action == "connection")
        {
            context.Result.Write(new { connection = "unsloth-hosted-unity" });
            return ExitCode.Success;
        }
        if (!ScopePattern.IsMatch(scope) || (action != "get_scene" && action != "add_meshes"))
            throw new ArgumentException("Invalid Studio chat operation.");
        if (EditorApplication.isPlayingOrWillChangePlaymode)
            throw new InvalidOperationException("Stop Play mode before opening or editing a chat scene.");
        var meshes = action == "add_meshes" ? ParseMeshes(payload) : Array.Empty<MeshInput>();
        var path = $"{Folder}/Chat_{scope}.unity";
        var scene = OpenScene(path);
        var roots = scene.GetRootGameObjects();
        if (action == "get_scene")
        {
            var objects = roots.Where(obj => obj.TryGetComponent<MeshRenderer>(out _)).Take(200)
                .Select(obj => new { name = obj.name, position = VectorArray(obj.transform.position) }).ToArray();
            context.Result.Write(new { scene = path, meshes = objects });
            return ExitCode.Success;
        }
        var names = new HashSet<string>(roots.Select(obj => obj.name), StringComparer.Ordinal);
        if (meshes.Any(mesh => !names.Add(mesh.name)))
            throw new ArgumentException("Use distinct mesh names that are unused in this scene.");
        var shader = Shader.Find("Standard");
        if (!shader) throw new InvalidOperationException("This project does not have the Standard shader.");
        var materials = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);
        // Defer imports so a batch of different colors does not refresh the project for each material.
        AssetDatabase.StartAssetEditing();
        try
        {
            foreach (var mesh in meshes)
                if (!materials.ContainsKey(mesh.color)) materials.Add(mesh.color, GetMaterial(shader, scope, mesh.color));
        }
        finally
        {
            AssetDatabase.StopAssetEditing();
        }
        var created = new List<GameObject>();
        try
        {
            foreach (var mesh in meshes)
            {
                var obj = GameObject.CreatePrimitive(Primitives[mesh.kind]);
                created.Add(obj);
                obj.name = mesh.name;
                obj.transform.position = VectorFrom(mesh.position);
                obj.transform.localScale = VectorFrom(mesh.scale);
                obj.GetComponent<MeshRenderer>().sharedMaterial = materials[mesh.color];
            }
            if (!EditorSceneManager.SaveScene(scene))
                throw new InvalidOperationException("Unity could not save the chat scene.");
        }
        catch
        {
            foreach (var obj in created) UnityEngine.Object.DestroyImmediate(obj);
            throw;
        }
        SceneView.RepaintAll();
        context.Result.Write(new { scene = path, created = created.Select(obj => obj.name).ToArray() });
        return ExitCode.Success;
    }

    private static MeshInput[] ParseMeshes(string payload)
    {
        var meshes = JsonUtility.FromJson<ToolInput>(payload)?.meshes;
        if (meshes == null || meshes.Length < 1 || meshes.Length > 24 || meshes.Any(mesh => mesh == null ||
            !NamePattern.IsMatch(mesh.name ?? "") || !Primitives.ContainsKey(mesh.kind ?? "") ||
            !ColorPattern.IsMatch(mesh.color ?? "") || !ValidVector(mesh.position, -100f, 100f) ||
            !ValidVector(mesh.scale, .01f, 100f)))
            throw new ArgumentException("Provide one to 24 valid Unity primitives.");
        return meshes;
    }

    private static bool ValidVector(float[] values, float min, float max) =>
        values is { Length: 3 } && values.All(value => value >= min && value <= max);

    private static Vector3 VectorFrom(float[] values) => new(values[0], values[1], values[2]);
    private static float[] VectorArray(Vector3 value) => new[] { value.x, value.y, value.z };

    private static Material GetMaterial(Shader shader, string scope, string hex)
    {
        var path = $"{Folder}/{scope}_{hex.Substring(1).ToLowerInvariant()}.mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (material) return material;
        ColorUtility.TryParseHtmlString(hex, out var color);
        material = new Material(shader) { color = color };
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    private static Scene OpenScene(string path)
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path == path) return scene;
        for (var index = 0; index < SceneManager.sceneCount; index++)
            if (SceneManager.GetSceneAt(index).isDirty)
                throw new InvalidOperationException("Save open scene changes before switching chats.");
        if (AssetDatabase.LoadAssetAtPath<SceneAsset>(path))
            scene = EditorSceneManager.OpenScene(path);
        else
        {
            if (!AssetDatabase.IsValidFolder(Folder)) AssetDatabase.CreateFolder("Assets", "UnslothChats");
            scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var sun = new GameObject("Studio Sun").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.transform.rotation = Quaternion.Euler(48, -25, 0);
            sun.shadows = LightShadows.Soft;
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(.69f, .76f, .88f);
            var camera = new GameObject("Studio Camera").AddComponent<Camera>();
            camera.transform.position = new Vector3(5.3f, 3.4f, -6.8f);
            camera.transform.LookAt(new Vector3(0, .5f, 0));
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(.19f, .26f, .4f);
            if (!EditorSceneManager.SaveScene(scene, path))
                throw new InvalidOperationException("Unity could not create the chat scene.");
        }
        if (SceneView.lastActiveSceneView is SceneView view)
            view.LookAtDirect(new Vector3(0, .55f, 0), Quaternion.Euler(25, -32, 0), 4.5f);
        return scene;
    }
}
