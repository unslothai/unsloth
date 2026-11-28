// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

#include "Async/Async.h"
#include "Containers/Ticker.h"
#include "Editor.h"
#include "EditorViewportClient.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformApplicationMisc.h"
#include "HAL/PlatformTime.h"
#include "HttpModule.h"
#include "IAssetViewport.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "ImageUtils.h"
#include "Interfaces/IHttpRequest.h"
#include "Interfaces/IHttpResponse.h"
#include "Internationalization/Regex.h"
#include "Json.h"
#include "LevelEditor.h"
#include "Math/RotationMatrix.h"
#include "Misc/Guid.h"
#include "Misc/ScopeLock.h"
#include "Modules/ModuleManager.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "UnrealClient.h"

class FUnslothPreviewModule final : public IModuleInterface
{
    static constexpr double InputPeriod = 1.0 / 60.0;
    static constexpr double IdleInputPeriod = 1.0 / 8.0;
    static constexpr double CapturePeriod = 1.0 / 60.0;

    struct FFrame
    {
        FIntPoint Size;
        TArray<FColor> Pixels;
        FString Binding;
        uint32 Session = 0;
    };

    struct FReadback
    {
        FRHIGPUTextureReadback Texture{FName(TEXT("UnslothViewport"))};
        FIntPoint Size = FIntPoint::ZeroValue;
        EPixelFormat TextureFormat = PF_Unknown;
        FString Binding;
        uint64 Sequence = 0;
        uint32 Session = 0;
    };

    FReadback Readbacks[3];
    uint64 CaptureSequence = 0; // Render thread only.
    uint32 ConnectionGeneration = 0;
    TAtomic<bool> bCaptureQueued{false};
    FCriticalSection FrameLock;
    FFrame PendingFrame;
    TArray<uint8> PendingJpeg;

    FString Endpoint;
    FString Token;
    FString Instance;
    FString Binding;
    FString EncodedBinding;
    TWeakObjectPtr<UWorld> BoundWorld;
    FHttpRequestPtr InputRequest;
    FHttpRequestPtr UploadRequest;
    TFuture<TArray<uint8>> Encoding;
    TWeakPtr<IAssetViewport> SelectedViewport;
    FTSTicker::FDelegateHandle Ticker;
    IConsoleObject* ConnectCommand = nullptr;
    IConsoleObject* DisconnectCommand = nullptr;
    IConsoleObject* BindCommand = nullptr;
    bool bStreaming = false;
    bool bRealtimeOverride = false;
    float Distance = 500.f;
    double NextInputAt = 0.0;
    double NextCaptureAt = 0.0;

    void UpdateRealtime(const TSharedPtr<IAssetViewport>& Viewport, bool bEnable)
    {
        if (!Viewport || bEnable == bRealtimeOverride) return;
        const FText Label = NSLOCTEXT("UnslothPreview", "Realtime", "Unsloth Studio Preview");
        auto& Client = Viewport->GetAssetViewportClient();
        if (bEnable && !Client.IsRealtime()) Client.AddRealtimeOverride(true, Label);
        if (!bEnable) Client.RemoveRealtimeOverride(Label, false);
        bRealtimeOverride = bEnable;
    }

    FHttpRequestRef Request(const TCHAR* Path, const TCHAR* Verb) const
    {
        auto Result = FHttpModule::Get().CreateRequest();
        Result->SetURL(Endpoint + Path);
        Result->SetVerb(Verb);
        Result->SetHeader(TEXT("Authorization"), TEXT("Bearer ") + Token);
        Result->SetHeader(TEXT("X-Unsloth-Preview-Instance"), Instance);
        if (!Binding.IsEmpty()) Result->SetHeader(TEXT("X-Unsloth-Preview-Binding"), Binding);
        Result->SetTimeout(1.f);
        return Result;
    }

    void Connect()
    {
        FString Pairing, Address, Secret;
        FPlatformApplicationMisc::ClipboardPaste(Pairing);
        Pairing.TrimStartAndEndInline();
        if (!Pairing.Split(TEXT(" "), &Address, &Secret) || Secret.IsEmpty()) return;
        const FRegexPattern Local(TEXT("^http://(127[.]0[.]0[.]1|\\[::1\\]):[0-9]+/api/editor-preview/adapter/unreal/[A-Za-z0-9_-]+$"));
        FRegexMatcher Match(Local, Address);
        if (!Match.FindNext() || Match.GetMatchEnding() != Address.Len())
        {
            UE_LOG(LogTemp, Warning, TEXT("Copy the Unreal pairing code from Unsloth Studio first."));
            return;
        }
        auto& LevelEditor = FModuleManager::LoadModuleChecked<FLevelEditorModule>("LevelEditor");
        TSharedPtr<IAssetViewport> Viewport = LevelEditor.GetFirstActiveViewport();
        if (!Viewport || !Viewport->GetAssetViewportClient().IsPerspective())
        {
            UE_LOG(LogTemp, Warning, TEXT("Open a perspective Level Editor viewport."));
            return;
        }
        Disconnect();
        SelectedViewport = Viewport;
        Endpoint = MoveTemp(Address);
        Token = MoveTemp(Secret);
        Instance = FGuid::NewGuid().ToString(EGuidFormats::Digits).ToLower();
        Ticker = FTSTicker::GetCoreTicker().AddTicker(
            FTickerDelegate::CreateRaw(this, &FUnslothPreviewModule::Tick));
    }

    void Disconnect()
    {
        ++ConnectionGeneration;
        if (Ticker.IsValid())
        {
            FTSTicker::GetCoreTicker().RemoveTicker(Ticker);
            Ticker.Reset();
        }
        for (FHttpRequestPtr* Pending : { &InputRequest, &UploadRequest })
        {
            if (!*Pending) continue;
            (*Pending)->OnProcessRequestComplete().Unbind();
            (*Pending)->CancelRequest();
            Pending->Reset();
        }
        if (Encoding.IsValid()) Encoding.Get();
        Encoding = TFuture<TArray<uint8>>();
        UpdateRealtime(SelectedViewport.Pin(), false);
        PendingJpeg.Reset();
        SelectedViewport.Reset();
        Endpoint.Reset();
        Token.Reset();
        Binding.Reset();
        BoundWorld.Reset();
        bStreaming = false;
        Distance = 500.f;
        NextInputAt = NextCaptureAt = 0.0;
    }

    void Bind(const TArray<FString>& Arguments)
    {
        if (!GEditor || Arguments.Num() != 1) return;
        const FString& Scope = Arguments[0];
        const FRegexPattern Pattern(TEXT("^[a-f0-9]{64}$"));
        FRegexMatcher Match(Pattern, Scope);
        if (!Match.FindNext() || Scope.Len() != 64) return;
        UWorld* World = GEditor->GetEditorWorldContext().World();
        if (!World || !World->GetOutermost()->GetName().Equals(TEXT("/Game/UnslothChats/Chat_") + Scope, ESearchCase::IgnoreCase)) return;
        if (Binding.StartsWith(Scope) && BoundWorld.Get() == World) return;
        BoundWorld = World;
        Binding = Scope + TEXT(".") + FGuid::NewGuid().ToString(EGuidFormats::Digits).ToLower();
        bStreaming = false;
        PendingJpeg.Reset();
    }

    bool Tick(float)
    {
        const auto Viewport = SelectedViewport.Pin();
        if (!Viewport || !GEditor) return true;
        if (!Binding.IsEmpty() && (GEditor->PlayWorld || BoundWorld.Get() != GEditor->GetEditorWorldContext().World()))
        {
            Binding.Reset();
            BoundWorld.Reset();
            bStreaming = false;
            PendingJpeg.Reset();
        }
        UpdateRealtime(Viewport, bStreaming && !GEditor->PlayWorld);
        const double Now = FPlatformTime::Seconds();
        if (!InputRequest && Now >= NextInputAt)
        {
            NextInputAt = Now + (bStreaming ? InputPeriod : IdleInputPeriod);
            InputRequest = Request(TEXT("/input"), TEXT("GET"));
            InputRequest->OnProcessRequestComplete().BindRaw(this, &FUnslothPreviewModule::ReceiveInput);
            if (!InputRequest->ProcessRequest()) InputRequest.Reset();
        }
        if (Encoding.IsValid() && Encoding.IsReady())
        {
            auto Body = Encoding.Get();
            Encoding = TFuture<TArray<uint8>>();
            if (bStreaming && EncodedBinding == Binding && !Body.IsEmpty()) PendingJpeg = MoveTemp(Body);
        }
        if (!bStreaming) PendingJpeg.Reset();
        if (!UploadRequest && !PendingJpeg.IsEmpty())
        {
            UploadRequest = Request(TEXT("/frame"), TEXT("POST"));
            UploadRequest->SetHeader(TEXT("Content-Type"), TEXT("image/jpeg"));
            UploadRequest->SetContent(MoveTemp(PendingJpeg));
            UploadRequest->OnProcessRequestComplete().BindLambda(
                [this](FHttpRequestPtr, FHttpResponsePtr, bool) { UploadRequest.Reset(); });
            if (!UploadRequest->ProcessRequest()) UploadRequest.Reset();
        }
        if (bStreaming && !GEditor->PlayWorld)
        {
            if (!Encoding.IsValid())
            {
                FFrame Frame;
                {
                    FScopeLock Lock(&FrameLock);
                    Frame = MoveTemp(PendingFrame);
                }
                if (Frame.Session == ConnectionGeneration && Frame.Binding == Binding && !Frame.Pixels.IsEmpty())
                    Encode(MoveTemp(Frame));
            }
            if (Now + .001 >= NextCaptureAt && !bCaptureQueued)
            {
                if (FViewport* Surface = Viewport->GetActiveViewport())
                {
                    NextCaptureAt = FMath::Max(Now - .004, NextCaptureAt) + CapturePeriod;
                    Capture(*Surface);
                }
            }
        }
        return true;
    }

    void ReceiveInput(FHttpRequestPtr Request, FHttpResponsePtr Response, bool bSuccess)
    {
        InputRequest.Reset();
        if (Request->GetHeader(TEXT("X-Unsloth-Preview-Binding")) != Binding) return;
        if (Response && (Response->GetResponseCode() == 401 || Response->GetResponseCode() == 409))
        {
            Disconnect();
            UE_LOG(LogTemp, Display, TEXT("Start a new preview in Unsloth Studio."));
            return;
        }
        TSharedPtr<FJsonObject> Data;
        bStreaming = bSuccess && Response && Response->GetResponseCode() == 200
            && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Response->GetContentAsString()), Data)
            && Data.IsValid() && Data->GetBoolField(TEXT("active"));
        const auto Viewport = SelectedViewport.Pin();
        if (!bStreaming || !Viewport || !GEditor || GEditor->PlayWorld) return;

        const double X = Data->GetNumberField(TEXT("orbit_x"));
        const double Y = Data->GetNumberField(TEXT("orbit_y"));
        const double PanX = Data->GetNumberField(TEXT("pan_x"));
        const double PanY = Data->GetNumberField(TEXT("pan_y"));
        const double Zoom = Data->GetNumberField(TEXT("zoom"));
        if (!X && !Y && !PanX && !PanY && !Zoom) return;
        FEditorViewportClient& Client = Viewport->GetAssetViewportClient();
        if (!Client.IsPerspective()) return;
        const FRotator Previous = Client.GetViewRotation();
        const FRotationMatrix Basis(Previous);
        FVector Pivot = Client.GetViewLocation() + Previous.Vector() * Distance;
        Pivot += (Basis.GetScaledAxis(EAxis::Z) * PanY - Basis.GetScaledAxis(EAxis::Y) * PanX) * Distance * 2;
        FRotator Rotation = Previous;
        Rotation.Yaw -= X * 180;
        Rotation.Pitch = FMath::Clamp(FRotator::NormalizeAxis(Rotation.Pitch - Y * 180), -89.0, 89.0);
        Distance = FMath::Clamp(Distance * FMath::Exp(static_cast<float>(Zoom) * 1.7f), 1.f, 100000.f);
        Client.SetViewRotation(Rotation);
        Client.SetViewLocation(Pivot - Rotation.Vector() * Distance);
        Client.Invalidate();
    }

    void Capture(FViewport& Viewport)
    {
        const FIntPoint Size = Viewport.GetSizeXY();
        if (Size.X < 1 || Size.Y < 1 || Size.X > 4096 || Size.Y > 4096) return;
        FTextureRHIRef Source = Viewport.GetRenderTargetTexture();
        if (!Source.IsValid()) return;
        if (Source->GetDesc().Extent != Size || (Source->GetFormat() != PF_B8G8R8A8 && Source->GetFormat() != PF_R8G8B8A8))
        {
            // Keep the viewport's own color conversion when its output is HDR.
            if (!Encoding.IsValid())
            {
                FFrame Frame{Size, {}, Binding, ConnectionGeneration};
                if (Viewport.ReadPixels(Frame.Pixels) && Frame.Pixels.Num() == Size.X * Size.Y)
                    Encode(MoveTemp(Frame));
            }
            return;
        }
        bCaptureQueued = true;
        ENQUEUE_RENDER_COMMAND(UnslothViewportReadback)(
            [this, Source = MoveTemp(Source), FrameBinding = Binding, Session = ConnectionGeneration, Size](FRHICommandListImmediate& RHICmdList)
        {
            FReadback* Available = nullptr;
            FReadback* Newest = nullptr;
            for (auto& Slot : Readbacks)
            {
                if (!Slot.Sequence) Available = &Slot;
                else if (Slot.Texture.IsReady() && Slot.Session == Session && Slot.Binding == FrameBinding &&
                    (!Newest || Slot.Sequence > Newest->Sequence)) Newest = &Slot;
            }
            for (auto& Slot : Readbacks)
            {
                if (!Slot.Sequence || !Slot.Texture.IsReady()) continue;
                if (&Slot == Newest)
                {
                    int32 Pitch = 0;
                    if (const void* Data = Slot.Texture.Lock(Pitch))
                    {
                        FFrame Frame{Slot.Size, {}, Slot.Binding, Session};
                        Frame.Pixels.SetNumUninitialized(Slot.Size.X * Slot.Size.Y);
                        const auto* Rows = static_cast<const FColor*>(Data);
                        for (int32 Y = 0; Y < Slot.Size.Y; ++Y)
                            FMemory::Memcpy(Frame.Pixels.GetData() + Y * Slot.Size.X, Rows + Y * Pitch,
                                Slot.Size.X * sizeof(FColor));
                        Slot.Texture.Unlock();
                        if (Slot.TextureFormat == PF_R8G8B8A8)
                            for (FColor& Pixel : Frame.Pixels) Swap(Pixel.R, Pixel.B);
                        FScopeLock Lock(&FrameLock);
                        PendingFrame = MoveTemp(Frame);
                    }
                }
                Slot.Sequence = 0;
                Available = &Slot;
            }
            if (Available)
            {
                Available->Size = Size;
                Available->TextureFormat = Source->GetFormat();
                Available->Binding = FrameBinding;
                Available->Session = Session;
                Available->Sequence = ++CaptureSequence;
                Available->Texture.EnqueueCopy(RHICmdList, Source.GetReference());
            }
            bCaptureQueued = false;
        });
    }

    void Encode(FFrame Frame)
    {
        auto Wrapper = FModuleManager::LoadModuleChecked<IImageWrapperModule>("ImageWrapper").CreateImageWrapper(EImageFormat::JPEG);
        if (!Wrapper) return;
        EncodedBinding = MoveTemp(Frame.Binding);
        Encoding = Async(EAsyncExecution::ThreadPool, [Source = Frame.Size, Wrapper, Pixels = MoveTemp(Frame.Pixels)]() mutable {
            TArray<uint8> Result;
            const float Scale = FMath::Min3(1.f, 1280.f / Source.X, 720.f / Source.Y);
            const FIntPoint Size(FMath::Max(1, FMath::RoundToInt(Source.X * Scale)),
                                 FMath::Max(1, FMath::RoundToInt(Source.Y * Scale)));
            if (Size != Source)
            {
                TArray<FColor> Resized;
                FImageUtils::ImageResize(Source.X, Source.Y, Pixels, Size.X, Size.Y, Resized, true, true);
                Pixels = MoveTemp(Resized);
            }
            if (Wrapper->SetRaw(Pixels.GetData(), Pixels.Num() * sizeof(FColor),
                                Size.X, Size.Y, ERGBFormat::BGRA, 8))
            {
                const auto& Jpeg = Wrapper->GetCompressed(76);
                if (Jpeg.Num() <= 4 * 1024 * 1024) Result.Append(Jpeg.GetData(), static_cast<int32>(Jpeg.Num()));
            }
            return Result;
        });
    }

    void StartupModule() override
    {
        auto& Console = IConsoleManager::Get();
        ConnectCommand = Console.RegisterConsoleCommand(
            TEXT("UnslothPreview.Connect"), TEXT("Read the pairing code from the clipboard and connect."),
            FConsoleCommandDelegate::CreateRaw(this, &FUnslothPreviewModule::Connect));
        DisconnectCommand = Console.RegisterConsoleCommand(
            TEXT("UnslothPreview.Disconnect"), TEXT("Disconnect the live viewport."),
            FConsoleCommandDelegate::CreateRaw(this, &FUnslothPreviewModule::Disconnect));
        BindCommand = Console.RegisterConsoleCommand(
            TEXT("UnslothPreview.Bind"), TEXT("Bind the viewport to the Studio chat level."),
            FConsoleCommandWithArgsDelegate::CreateRaw(this, &FUnslothPreviewModule::Bind));
    }

    void ShutdownModule() override
    {
        Disconnect();
        FlushRenderingCommands();
        IConsoleManager::Get().UnregisterConsoleObject(ConnectCommand);
        IConsoleManager::Get().UnregisterConsoleObject(DisconnectCommand);
        IConsoleManager::Get().UnregisterConsoleObject(BindCommand);
    }
};

IMPLEMENT_MODULE(FUnslothPreviewModule, UnslothPreview)
