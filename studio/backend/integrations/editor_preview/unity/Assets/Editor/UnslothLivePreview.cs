// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

using System;
using System.IO;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Networking;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

internal sealed class UnslothLivePreview : EditorWindow
{
    private const double FramePeriod = 1.0 / 60;
    private const int MaxReadbacks = 3;

    [Serializable]
    private sealed class Gesture
    {
        public bool active;
        public float orbit_x, orbit_y, pan_x, pan_y, zoom;
    }

    private string pairing = "", endpoint = "", token = "", status = "Disconnected";
    private string instance;
    private string hostCode = "", binding = "", bindingScope = "";
    private readonly string pairingFile = Environment.GetEnvironmentVariable("UNSLOTH_UNITY_PAIRING_FILE");
    private static readonly Regex ScopedScene = new(@"\AAssets/UnslothChats/Chat_([a-f0-9]{64})[.]unity\z");
    private double nextPairingCheck;
    private SceneView viewport;
    private UnityWebRequest input, upload;
    private double nextPoll, nextFrame;
    private int generation;
    private bool streaming;
    private int readbacks;
    private long captured, latestReadback;
    private byte[] pixels, queuedPixels, jpeg;
    private bool pixelsReady;
    private uint queuedWidth, queuedHeight;
    private Task<byte[]> encoding;
    private int encodingGeneration;

    [MenuItem("Window/Unsloth/Live Preview")]
    private static void Open() => GetWindow<UnslothLivePreview>("Unsloth Preview");

    [InitializeOnLoadMethod]
    private static void OpenHostedPreview()
    {
        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("UNSLOTH_UNITY_PAIRING_FILE")))
            EditorApplication.delayCall += Open;
    }

    private void OnEnable()
    {
        EditorApplication.update += Tick;
        Camera.onPostRender += Capture;
        RenderPipelineManager.endCameraRendering += CaptureSrp;
    }

    private void OnDisable()
    {
        EditorApplication.update -= Tick;
        Camera.onPostRender -= Capture;
        RenderPipelineManager.endCameraRendering -= CaptureSrp;
        Disconnect();
        if (encoding != null)
        {
            try { encoding.GetAwaiter().GetResult(); }
            catch (Exception error) { Debug.LogException(error); }
            encoding = null;
        }
    }

    private void OnGUI()
    {
        EditorGUILayout.LabelField("Unsloth Studio Live Preview", EditorStyles.boldLabel);
        EditorGUILayout.LabelField(status);
        if (endpoint.Length == 0)
        {
            pairing = EditorGUILayout.PasswordField("Pairing code", pairing);
            if (GUILayout.Button("Connect preview")) Connect();
        }
        else if (GUILayout.Button("Disconnect")) Disconnect();
    }

    private void Connect()
    {
        var parts = pairing.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != 2 || !Regex.IsMatch(parts[0],
            @"\Ahttp://(?:127\.0\.0\.1|\[::1\]):[0-9]+/api/editor-preview/adapter/unity/[A-Za-z0-9_-]+\z"))
        {
            status = "Paste the Unity pairing code from Unsloth Studio.";
            return;
        }
        viewport = FindSceneView();
        if (viewport == null || !SystemInfo.supportsAsyncGPUReadback)
        {
            status = "Open a Scene view on a graphics backend that supports GPU readback.";
            return;
        }
        endpoint = parts[0];
        token = parts[1];
        instance = string.IsNullOrEmpty(pairingFile) ? Guid.NewGuid().ToString("N") : HostedInstance();
        pairing = "";
        status = "Connecting";
    }

    private static SceneView FindSceneView()
    {
        var view = SceneView.lastActiveSceneView;
        if (view != null) return view;
        return SceneView.sceneViews.Count > 0 ? SceneView.sceneViews[0] as SceneView : null;
    }

    private string HostedInstance()
    {
        var key = "Unsloth.Preview.Instance:" + endpoint;
        var value = SessionState.GetString(key, "");
        if (value.Length > 0) return value;
        value = Guid.NewGuid().ToString("N");
        SessionState.SetString(key, value);
        return value;
    }

    private string HostedBinding(string scope)
    {
        var key = "Unsloth.Preview.Binding:" + endpoint;
        var previous = SessionState.GetString(key, "");
        if (scope.Length > 0 && previous.StartsWith(scope + ".", StringComparison.Ordinal)) return previous;
        var value = scope.Length > 0 ? scope + "." + Guid.NewGuid().ToString("N") : "";
        SessionState.SetString(key, value);
        return value;
    }

    private void Disconnect()
    {
        generation++;
        streaming = false;
        jpeg = null;
        pixelsReady = false;
        endpoint = token = "";
        binding = bindingScope = "";
        status = "Disconnected";
        input?.Dispose();
        upload?.Dispose();
        input = upload = null;
    }

    private void Send(UnityWebRequest request)
    {
        request.redirectLimit = 0;
        request.timeout = 1;
        request.SetRequestHeader("Authorization", "Bearer " + token);
        request.SetRequestHeader("X-Unsloth-Preview-Instance", instance);
        if (binding.Length > 0) request.SetRequestHeader("X-Unsloth-Preview-Binding", binding);
        request.SendWebRequest();
    }

    private void UpdateHostedPreview()
    {
        var now = EditorApplication.timeSinceStartup;
        if (now >= nextPairingCheck)
        {
            nextPairingCheck = now + .5;
            if (File.Exists(pairingFile))
            {
                string code;
                try { code = File.ReadAllText(pairingFile).Trim(); }
                catch (IOException) { return; }
                if (code != hostCode)
                {
                    Disconnect();
                    pairing = code;
                    Connect();
                    if (endpoint.Length > 0) hostCode = code;
                }
            }
        }
        if (endpoint.Length == 0) return;
        if (viewport == null) viewport = FindSceneView();
        var match = ScopedScene.Match(SceneManager.GetActiveScene().path);
        var scope = !EditorApplication.isPlayingOrWillChangePlaymode && match.Success ? match.Groups[1].Value : "";
        if (scope == bindingScope) return;
        generation++;
        input?.Dispose();
        upload?.Dispose();
        input = upload = null;
        streaming = false;
        jpeg = null;
        pixelsReady = false;
        bindingScope = scope;
        binding = HostedBinding(scope);
    }

    private void Tick()
    {
        if (!string.IsNullOrEmpty(pairingFile)) UpdateHostedPreview();
        if (endpoint.Length == 0) return;
        if (input != null && input.isDone)
        {
            var request = input;
            input = null;
            using (request)
            {
                if (request.responseCode == 401 || request.responseCode == 409)
                {
                    Disconnect();
                    status = "Start a new preview in Studio";
                    Repaint();
                    return;
                }
                var gesture = request.result == UnityWebRequest.Result.Success
                    ? JsonUtility.FromJson<Gesture>(request.downloadHandler.text) : null;
                streaming = gesture != null && gesture.active;
                var nextStatus = streaming ? "Live" : "Waiting for Studio";
                if (viewport == null) nextStatus = "The selected Scene view was closed";
                if (status != nextStatus) { status = nextStatus; Repaint(); }
                if (streaming && viewport != null) Navigate(gesture);
            }
        }
        if (upload != null && upload.isDone)
        {
            upload.Dispose();
            upload = null;
        }
        if (encoding != null && encoding.IsCompleted)
        {
            try
            {
                var result = encoding.GetAwaiter().GetResult();
                if (streaming && encodingGeneration == generation) jpeg = result;
            }
            catch (Exception error) { Debug.LogException(error); }
            encoding = null;
        }
        if (streaming && upload == null && jpeg != null)
        {
            upload = new UnityWebRequest(endpoint + "/frame", "POST");
            upload.uploadHandler = new UploadHandlerRaw(jpeg) { contentType = "image/jpeg" };
            Send(upload);
            jpeg = null;
        }
        if (streaming && pixelsReady && encoding == null)
        {
            (pixels, queuedPixels) = (queuedPixels, pixels);
            var inputPixels = pixels;
            var width = queuedWidth;
            var height = queuedHeight;
            pixelsReady = false;
            encodingGeneration = generation;
            encoding = Task.Run(() => ImageConversion.EncodeArrayToJPG(inputPixels,
                GraphicsFormat.R8G8B8A8_UNorm, width, height, 0, 76));
        }
        var now = EditorApplication.timeSinceStartup;
        if (input == null && now >= nextPoll)
        {
            nextPoll = now + (streaming ? FramePeriod : .125);
            input = UnityWebRequest.Get(endpoint + "/input");
            Send(input);
        }
        if (streaming && viewport != null && now + .001 >= nextFrame && readbacks < MaxReadbacks)
            viewport.Repaint();
    }

    private void Navigate(Gesture gesture)
    {
        if (gesture.orbit_x == 0 && gesture.orbit_y == 0 && gesture.pan_x == 0 && gesture.pan_y == 0 && gesture.zoom == 0)
            return;
        var rotation = viewport.rotation;
        var pivot = viewport.pivot + rotation * new Vector3(-gesture.pan_x, gesture.pan_y, 0) * viewport.size * 2;
        var yaw = Quaternion.AngleAxis(gesture.orbit_x * 180, Vector3.up);
        var pitch = Quaternion.AngleAxis(gesture.orbit_y * 180, Vector3.right);
        var size = Mathf.Clamp(viewport.size * Mathf.Exp(gesture.zoom * 1.7f), .01f, 10000f);
        viewport.LookAtDirect(pivot, yaw * rotation * pitch, size);
    }

    private void CaptureSrp(ScriptableRenderContext _, Camera camera) => Capture(camera);

    private void Capture(Camera camera)
    {
        var now = EditorApplication.timeSinceStartup;
        if (!streaming || viewport == null || viewport.camera != camera || readbacks >= MaxReadbacks || now + .001 < nextFrame)
            return;
        var source = camera.targetTexture;
        if (source == null || source.width < 1 || source.height < 1) return;
        nextFrame = Math.Max(now - .004, nextFrame) + FramePeriod;
        var scale = Mathf.Min(1f, 1280f / source.width, 720f / source.height);
        var width = Mathf.Max(1, Mathf.RoundToInt(source.width * scale));
        var height = Mathf.Max(1, Mathf.RoundToInt(source.height * scale));
        var target = RenderTexture.GetTemporary(width, height, 0, RenderTextureFormat.ARGB32);
        var previous = RenderTexture.active;
        Graphics.Blit(source, target);
        RenderTexture.active = previous;
        var session = generation;
        var sequence = ++captured;
        readbacks++;
        AsyncGPUReadback.Request(target, 0, TextureFormat.RGBA32, result =>
        {
            try
            {
                if (result.hasError || generation != session || !streaming || sequence <= latestReadback) return;
                var data = result.GetData<byte>();
                if (queuedPixels == null || queuedPixels.Length != data.Length) queuedPixels = new byte[data.Length];
                data.CopyTo(queuedPixels);
                latestReadback = sequence;
                queuedWidth = (uint)width;
                queuedHeight = (uint)height;
                pixelsReady = true;
            }
            finally
            {
                readbacks--;
                RenderTexture.ReleaseTemporary(target);
            }
        });
    }
}
