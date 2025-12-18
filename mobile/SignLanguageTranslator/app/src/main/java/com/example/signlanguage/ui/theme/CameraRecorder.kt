package com.example.signlanguage.ui.components

import android.Manifest
import android.content.pm.PackageManager
import android.util.Log
import android.util.Rational
import android.view.Surface
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.ViewPort
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.video.VideoCapture.withOutput
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.UUID

/**
 * ✅ CameraRecorder (무음 녹화 전용)
 * - 기본(normal): FIT_CENTER (원본 비율 유지, 여백(레터박스) 가능) / 녹화 결과는 보통 16:9
 * - 풀스크린(fullScreen): ViewPort(9:16) + FILL_CENTER로 "프리뷰=녹화결과"가 되게 동일 크롭
 * - 녹화 중: 프리뷰 테두리 빨간색
 *
 * ✅ 광각(0.6x 등) 방지:
 *   bind 직후에 zoomRatio를 1.0f로 강제 리셋
 */
@Composable
fun CameraRecorder(
    isRecording: Boolean,
    onRecordingComplete: (File) -> Unit,
    onRecordingError: (String) -> Unit,
    modifier: Modifier = Modifier,
    fullScreen: Boolean = false
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

    var granted by remember { mutableStateOf(hasCameraPermission()) }

    // 앱 복귀 시 권한 갱신
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                granted = hasCameraPermission()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    // PreviewView
    val previewView = remember {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    // fullScreen 변화에 따라 프리뷰 스케일 타입 변경
    LaunchedEffect(fullScreen) {
        previewView.scaleType = if (fullScreen) {
            PreviewView.ScaleType.FILL_CENTER // 여백 제거(크롭)
        } else {
            PreviewView.ScaleType.FIT_CENTER  // 원본 비율 유지(여백 가능)
        }
    }

    var videoCapture by remember { mutableStateOf<VideoCapture<Recorder>?>(null) }
    var recording by remember { mutableStateOf<Recording?>(null) }

    // ✅ 광각(0.6x 등) 방지: bind 직후 1x로 강제
    fun forceZoomTo1x(camera: Camera?) {
        try {
            if (camera == null) return
            // setZoomRatio(1.0f)로 “기본(1x)”에 맞춤
            camera.cameraControl.setZoomRatio(1.0f)
            // 일부 기기에서 linearZoom도 같이 잡아주면 더 안정적
            camera.cameraControl.setLinearZoom(0.0f)

            val zr = camera.cameraInfo.zoomState.value?.zoomRatio
            Log.d("CameraRecorder", "🔎 zoom reset -> zoomRatio=$zr")
        } catch (e: Exception) {
            Log.w("CameraRecorder", "zoom reset failed: ${e.message}")
        }
    }

    // 카메라 바인딩 (fullScreen 모드에 따라 방식 변경)
    LaunchedEffect(granted, fullScreen) {
        if (!granted) {
            videoCapture = null
            return@LaunchedEffect
        }

        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()

                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

                val recorder = Recorder.Builder()
                    .setQualitySelector(QualitySelector.from(Quality.HD))
                    .build()

                videoCapture = withOutput(recorder)

                cameraProvider.unbindAll()

                val camera: Camera = if (fullScreen) {
                    // ✅ 풀스크린: 9:16 뷰포트로 preview/recording 둘 다 동일 크롭
                    val rotation = previewView.display?.rotation ?: Surface.ROTATION_0

                    val viewPort = ViewPort.Builder(
                        Rational(9, 16),
                        rotation
                    ).setScaleType(ViewPort.FILL_CENTER)
                        .build()

                    val group = UseCaseGroup.Builder()
                        .addUseCase(preview)
                        .addUseCase(videoCapture!!)
                        .setViewPort(viewPort)
                        .build()

                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        group
                    )
                } else {
                    // ✅ 기본: 크롭 없이 바인딩
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        videoCapture
                    )
                }

                // ✅ 여기서 1x 강제
                forceZoomTo1x(camera)

                Log.d(
                    "CameraRecorder",
                    if (fullScreen) "✅ Camera bind success (FULLSCREEN 9:16 crop)"
                    else "✅ Camera bind success (NORMAL)"
                )
            } catch (e: Exception) {
                Log.e("CameraRecorder", "❌ Camera bind fail", e)
                onRecordingError("카메라 초기화 실패: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    // 녹화 start/stop
    LaunchedEffect(isRecording) {
        val vc = videoCapture ?: return@LaunchedEffect

        if (isRecording && recording == null) {
            val name = SimpleDateFormat("yyyy-MM-dd-HH-mm-ss-SSS", Locale.US)
                .format(System.currentTimeMillis())

            val videoFile = File(
                context.filesDir,
                "video_${name}_${UUID.randomUUID().toString().take(6)}.mp4"
            )

            val outputOptions = FileOutputOptions.Builder(videoFile).build()

            try {
                val pending = vc.output.prepareRecording(context, outputOptions)
                recording = pending.start(ContextCompat.getMainExecutor(context)) { event ->
                    when (event) {
                        is VideoRecordEvent.Start -> {
                            Log.d("CameraRecorder", "✅ Recording started")
                        }

                        is VideoRecordEvent.Finalize -> {
                            if (event.hasError()) {
                                Log.e("CameraRecorder", "❌ Finalize error=${event.error}")
                                videoFile.delete()
                                onRecordingError("녹화 실패 (Finalize error=${event.error})")
                            } else {
                                Log.d("CameraRecorder", "✅ Recording finalized: ${videoFile.absolutePath}")
                                onRecordingComplete(videoFile)
                            }
                            recording = null
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e("CameraRecorder", "❌ Recording start fail", e)
                onRecordingError("녹화 시작 실패: ${e.message}")
            }
        }

        if (!isRecording && recording != null) {
            try {
                recording?.stop()
            } catch (e: Exception) {
                Log.e("CameraRecorder", "❌ Recording stop fail", e)
            }
        }
    }

    // Cleanup
    DisposableEffect(Unit) {
        onDispose {
            try { recording?.stop() } catch (_: Exception) {}
        }
    }

    val isActuallyRecording = (recording != null)

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        if (!granted) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFF1A1A1A))
                    .padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center
            ) {
                androidx.compose.material3.Text(text = "📹", fontSize = 72.sp)
                Spacer(modifier = Modifier.height(24.dp))
                androidx.compose.material3.Text(
                    text = "카메라 권한이 필요합니다",
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color.White,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(16.dp))
                androidx.compose.material3.Text(
                    text = "설정 → 앱 → 권한에서 카메라를 허용해주세요",
                    fontSize = 16.sp,
                    color = Color.LightGray,
                    textAlign = TextAlign.Center
                )
            }
        } else {
            val previewModifier = Modifier
                .fillMaxSize()
                .then(if (isActuallyRecording) Modifier.border(6.dp, Color.Red) else Modifier)

            AndroidView(
                factory = { previewView },
                modifier = previewModifier
            )
        }
    }
}
