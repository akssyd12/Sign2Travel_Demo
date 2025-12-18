package com.example.signlanguage.ui.translator

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.signlanguage.ui.components.CameraRecorder
import com.example.signlanguage.ui.components.VideoPlayer
import com.example.signlanguage.ui.theme.LocalUIScale
import com.example.signlanguage.ui.viewmodel.AuthViewModel
import com.example.signlanguage.ui.viewmodel.TranslationState
import com.example.signlanguage.ui.viewmodel.TranslatorViewModel
import kotlinx.coroutines.launch
import java.io.File

enum class TranslationMode {
    SIGN_TO_TEXT,
    TEXT_TO_SIGN
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TranslatorScreen(
    onNavigateToProfile: () -> Unit = {},
    onNavigateToLogin: () -> Unit = {},
    onNavigateToSettings: () -> Unit = {},
    onNavigateToGuide: () -> Unit = {}
) {
    val scale = LocalUIScale.current
    val context = LocalContext.current
    val drawerState = rememberDrawerState(initialValue = DrawerValue.Closed)
    val scope = rememberCoroutineScope()

    val translatorViewModel: TranslatorViewModel = viewModel()
    val authViewModel: AuthViewModel = viewModel()
    val translationState by translatorViewModel.translationState.collectAsState()
    val isLoggedIn by authViewModel.isLoggedIn.collectAsState()

    var translationMode by remember { mutableStateOf(TranslationMode.SIGN_TO_TEXT) }
    var recognizedText by remember { mutableStateOf("") }
    var inputText by remember { mutableStateOf("") }
    var isRecording by remember { mutableStateOf(false) }

    // ✅ 풀스크린 카메라 표시 상태
    var showFullScreenCamera by remember { mutableStateOf(false) }

    var videoUrl by remember { mutableStateOf<String?>(null) }
    var koreanText by remember { mutableStateOf("") }
    var recordedVideoFile by remember { mutableStateOf<File?>(null) }

    // 모달 상태
    var showVideoModal by remember { mutableStateOf(false) }

    // 초기 가이드 표시 여부
    var showInitialGuide by remember { mutableStateOf(true) }

    // 상단 안내
    val headerTitleText = "I'm deaf."
    val headerBodyText = when (translationMode) {
        TranslationMode.SIGN_TO_TEXT -> "Please show me sign language on the screen below."
        TranslationMode.TEXT_TO_SIGN -> "Enter English below to translate into sign language."
    }

    // 번역 결과 관찰 (토스트 제거)
    LaunchedEffect(translationState) {
        when (val state = translationState) {
            is TranslationState.KslToEngSuccess -> {
                recognizedText = state.englishText
                koreanText = state.koreanText
            }
            is TranslationState.EngToKslSuccess -> {
                koreanText = state.koreanText
                val baseUrl = "http://ceprj2.gachon.ac.kr:65038"
                videoUrl = baseUrl + state.videoUrl
                showVideoModal = true
            }
            is TranslationState.Error -> {
                // 시연용: 토스트 X
            }
            else -> {}
        }
    }

    // ✅ 풀스크린 카메라 Dialog (SIGN_TO_TEXT 전용)
    if (showFullScreenCamera && translationMode == TranslationMode.SIGN_TO_TEXT) {
        Dialog(
            onDismissRequest = {
                if (isRecording) isRecording = false
                showFullScreenCamera = false
            },
            properties = DialogProperties(usePlatformDefaultWidth = false)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black)
            ) {
                CameraRecorder(
                    isRecording = isRecording,
                    fullScreen = true,
                    onRecordingComplete = { file ->
                        recordedVideoFile = file
                        translatorViewModel.translateKslVideoToEng(
                            videoFile = file,
                            sessionId = "session_${System.currentTimeMillis()}"
                        )
                    },
                    onRecordingError = { _ ->
                        isRecording = false
                        showFullScreenCamera = false
                    },
                    modifier = Modifier.fillMaxSize()
                )

                FloatingActionButton(
                    onClick = {
                        if (!isRecording) {
                            isRecording = true
                        } else {
                            isRecording = false
                            showFullScreenCamera = false
                        }
                    },
                    containerColor = if (isRecording) Color(0xFFEF5350) else Color(0xFF66BB6A),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = scale.dp(28))
                        .size(scale.dp(88))
                ) {
                    Icon(
                        imageVector = if (isRecording) Icons.Default.Stop else Icons.Default.FiberManualRecord,
                        contentDescription = if (isRecording) "Stop" else "Record",
                        tint = Color.White,
                        modifier = Modifier.size(scale.dp(42))
                    )
                }

                IconButton(
                    onClick = {
                        if (isRecording) isRecording = false
                        showFullScreenCamera = false
                    },
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(scale.dp(12))
                ) {
                    Icon(
                        imageVector = Icons.Default.Close,
                        contentDescription = "닫기",
                        tint = Color.White
                    )
                }
            }
        }
    }

    // 비디오 모달
    if (showVideoModal && videoUrl != null) {
        Dialog(
            onDismissRequest = { showVideoModal = false },
            properties = DialogProperties(usePlatformDefaultWidth = false)
        ) {
            Card(
                modifier = Modifier
                    .fillMaxWidth(0.95f)
                    .fillMaxHeight(0.8f),
                shape = RoundedCornerShape(scale.dp(24)),
                colors = CardDefaults.cardColors(
                    containerColor = Color(0xFF2A2A3E)
                )
            ) {
                Column(modifier = Modifier.fillMaxSize()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(scale.dp(20)),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "🤟 Sign Video",
                            fontSize = scale.sp(28),
                            fontWeight = FontWeight.Bold,
                            color = Color.White
                        )
                        IconButton(onClick = { showVideoModal = false }) {
                            Icon(
                                imageVector = Icons.Default.Close,
                                contentDescription = "닫기",
                                tint = Color.White,
                                modifier = Modifier.size(scale.dp(32))
                            )
                        }
                    }

                    if (koreanText.isNotEmpty()) {
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = scale.dp(20)),
                            colors = CardDefaults.cardColors(
                                containerColor = Color(0xFFE8F5E9)
                            ),
                            shape = RoundedCornerShape(scale.dp(16))
                        ) {
                            Text(
                                text = koreanText,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(scale.dp(20)),
                                fontSize = scale.sp(24),
                                fontWeight = FontWeight.Medium,
                                color = Color(0xFF2E7D32),
                                textAlign = TextAlign.Center
                            )
                        }
                        Spacer(modifier = Modifier.height(scale.dp(20)))
                    }

                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f)
                            .padding(horizontal = scale.dp(20)),
                        shape = RoundedCornerShape(scale.dp(20))
                    ) {
                        VideoPlayer(
                            videoUrl = videoUrl!!,
                            modifier = Modifier.fillMaxSize()
                        )
                    }

                    Spacer(modifier = Modifier.height(scale.dp(20)))

                    Button(
                        onClick = { showVideoModal = false },
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = scale.dp(20))
                            .padding(bottom = scale.dp(20))
                            .height(scale.dp(60)),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF66BB6A)
                        ),
                        shape = RoundedCornerShape(scale.dp(16))
                    ) {
                        Text(
                            text = "확인",
                            fontSize = scale.sp(24),
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }
        }
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            DrawerMenu(
                scale = scale,
                isLoggedIn = isLoggedIn,
                onLoginClick = {
                    scope.launch {
                        drawerState.close()
                        onNavigateToLogin()
                    }
                },
                onLogoutClick = {
                    scope.launch {
                        authViewModel.logout()
                        drawerState.close()
                    }
                },
                onSettingsClick = {
                    scope.launch {
                        drawerState.close()
                        onNavigateToSettings()
                    }
                },
                onGuideClick = {
                    scope.launch {
                        drawerState.close()
                        onNavigateToGuide()
                    }
                },
                onClose = { scope.launch { drawerState.close() } }
            )
        }
    ) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = { },
                    navigationIcon = {
                        IconButton(onClick = { scope.launch { drawerState.open() } }) {
                            Icon(
                                imageVector = Icons.Default.Menu,
                                contentDescription = "메뉴",
                                tint = Color.White,
                                modifier = Modifier.size(scale.dp(32))
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = Color(0xFF5C6BC0)
                    )
                )
            },
            bottomBar = {
                NavigationBar(containerColor = Color.White) {
                    NavigationBarItem(
                        selected = true,
                        onClick = { },
                        icon = {
                            Icon(
                                imageVector = Icons.Default.Translate,
                                contentDescription = "번역",
                                modifier = Modifier.size(scale.dp(36))
                            )
                        },
                        label = {
                            Text(
                                "번역",
                                fontSize = scale.sp(20),
                                fontWeight = FontWeight.Bold
                            )
                        },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = Color(0xFF5C6BC0),
                            selectedTextColor = Color(0xFF5C6BC0)
                        )
                    )
                    NavigationBarItem(
                        selected = false,
                        onClick = onNavigateToProfile,
                        icon = {
                            Icon(
                                imageVector = Icons.Default.Person,
                                contentDescription = "프로필",
                                modifier = Modifier.size(scale.dp(36))
                            )
                        },
                        label = {
                            Text(
                                "프로필",
                                fontSize = scale.sp(20),
                                fontWeight = FontWeight.Bold
                            )
                        }
                    )
                }
            }
        ) { paddingValues ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(paddingValues)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color(0xFFF5F5F5))
                        .padding(scale.dp(18)),
                    verticalArrangement = Arrangement.spacedBy(scale.dp(18))
                ) {
                    // 상단 안내
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFFE3F2FD)),
                        shape = RoundedCornerShape(scale.dp(16))
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(scale.dp(24)),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = headerTitleText,
                                modifier = Modifier.fillMaxWidth(),
                                textAlign = TextAlign.Center,
                                color = Color(0xFF1976D2),
                                fontSize = scale.sp(26),
                                fontWeight = FontWeight.Bold,
                                lineHeight = scale.sp(34)
                            )
                            Spacer(modifier = Modifier.height(scale.dp(8)))
                            Text(
                                text = headerBodyText,
                                modifier = Modifier.fillMaxWidth(),
                                textAlign = TextAlign.Center,
                                color = Color(0xFF1976D2),
                                fontSize = scale.sp(20),
                                fontWeight = FontWeight.Medium,
                                lineHeight = scale.sp(28)
                            )
                        }
                    }

                    // 카메라/영상 섹션 (기본 프리뷰)
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .fillMaxHeight(0.5f),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFF5C6BC0)),
                        shape = RoundedCornerShape(scale.dp(20))
                    ) {
                        Box(modifier = Modifier.fillMaxSize()) {
                            Box(
                                modifier = Modifier.fillMaxSize(),
                                contentAlignment = Alignment.Center
                            ) {
                                when (translationMode) {
                                    TranslationMode.SIGN_TO_TEXT -> {
                                        CameraRecorder(
                                            isRecording = false,
                                            fullScreen = false,
                                            onRecordingComplete = { },
                                            onRecordingError = { },
                                            modifier = Modifier.fillMaxSize()
                                        )

                                        if (translationState is TranslationState.Loading) {
                                            Box(
                                                modifier = Modifier
                                                    .fillMaxSize()
                                                    .background(Color.Black.copy(alpha = 0.7f)),
                                                contentAlignment = Alignment.Center
                                            ) {
                                                CircularProgressIndicator(
                                                    color = Color(0xFF66BB6A),
                                                    modifier = Modifier.size(scale.dp(60)),
                                                    strokeWidth = scale.dp(6)
                                                )
                                            }
                                        }
                                    }

                                    TranslationMode.TEXT_TO_SIGN -> {
                                        Column(
                                            modifier = Modifier.fillMaxSize(),
                                            horizontalAlignment = Alignment.CenterHorizontally,
                                            verticalArrangement = Arrangement.Center
                                        ) {
                                            Row(horizontalArrangement = Arrangement.spacedBy(scale.dp(50))) {
                                                Text(text = "👋", fontSize = scale.sp(120))
                                                Text(text = "👋", fontSize = scale.sp(120))
                                            }

                                            if (translationState is TranslationState.Loading) {
                                                Spacer(modifier = Modifier.height(scale.dp(40)))
                                                CircularProgressIndicator(
                                                    color = Color.White,
                                                    modifier = Modifier.size(scale.dp(60)),
                                                    strokeWidth = scale.dp(6)
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // ✅ 모드 스위치 + 실행 버튼
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = scale.dp(4)),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // ✅✅ 여기만 변경: 텍스트 삭제 -> 양방향 화살표만
                        Card(
                            onClick = {
                                translationMode = when (translationMode) {
                                    TranslationMode.SIGN_TO_TEXT -> TranslationMode.TEXT_TO_SIGN
                                    TranslationMode.TEXT_TO_SIGN -> TranslationMode.SIGN_TO_TEXT
                                }

                                // 상태 초기화
                                isRecording = false
                                showFullScreenCamera = false
                                recognizedText = ""
                                inputText = ""
                                videoUrl = null
                                koreanText = ""
                                recordedVideoFile = null
                                showVideoModal = false
                                translatorViewModel.resetState()
                            },
                            colors = CardDefaults.cardColors(containerColor = Color(0xFF5C6BC0)),
                            shape = RoundedCornerShape(scale.dp(40)),
                            elevation = CardDefaults.cardElevation(defaultElevation = scale.dp(4)),
                            modifier = Modifier
                                .height(scale.dp(64))
                                .width(scale.dp(84))
                        ) {
                            Box(
                                modifier = Modifier.fillMaxSize(),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Default.SwapHoriz,
                                    contentDescription = "모드 전환",
                                    tint = Color.White,
                                    modifier = Modifier.size(scale.dp(34))
                                )
                            }
                        }

                        FloatingActionButton(
                            onClick = {
                                when (translationMode) {
                                    TranslationMode.SIGN_TO_TEXT -> {
                                        showFullScreenCamera = true
                                    }
                                    TranslationMode.TEXT_TO_SIGN -> {
                                        if (inputText.isNotEmpty()) {
                                            translatorViewModel.translateEngToKsl(inputText)
                                        }
                                    }
                                }
                            },
                            containerColor = Color(0xFF66BB6A),
                            modifier = Modifier.size(scale.dp(80))
                        ) {
                            Icon(
                                imageVector = when (translationMode) {
                                    TranslationMode.SIGN_TO_TEXT -> Icons.Default.Videocam
                                    TranslationMode.TEXT_TO_SIGN -> Icons.Default.Translate
                                },
                                contentDescription = "실행",
                                tint = Color.White,
                                modifier = Modifier.size(scale.dp(40))
                            )
                        }
                    }

                    // 텍스트 섹션
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(scale.dp(140)),
                        colors = CardDefaults.cardColors(containerColor = Color.White),
                        shape = RoundedCornerShape(scale.dp(16))
                    ) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(scale.dp(24))
                        ) {
                            when (translationMode) {
                                TranslationMode.SIGN_TO_TEXT -> {
                                    if (recognizedText.isEmpty() && koreanText.isEmpty()) {
                                        Column(
                                            modifier = Modifier.align(Alignment.Center),
                                            horizontalAlignment = Alignment.CenterHorizontally
                                        ) {
                                            Icon(
                                                imageVector = Icons.Default.Message,
                                                contentDescription = null,
                                                tint = Color.Gray.copy(alpha = 0.3f),
                                                modifier = Modifier.size(scale.dp(64))
                                            )
                                            Spacer(modifier = Modifier.height(scale.dp(12)))
                                            Text(
                                                text = "번역된 텍스트가\n여기에 표시됩니다",
                                                color = Color.Gray,
                                                fontSize = scale.sp(20),
                                                textAlign = TextAlign.Center,
                                                lineHeight = scale.sp(28)
                                            )
                                        }
                                    } else {
                                        Column {
                                            if (koreanText.isNotEmpty()) {
                                                Text(
                                                    text = koreanText,
                                                    color = Color(0xFF5C6BC0),
                                                    fontSize = scale.sp(22),
                                                    fontWeight = FontWeight.Bold
                                                )
                                                Spacer(modifier = Modifier.height(scale.dp(12)))
                                            }
                                            Text(
                                                text = recognizedText,
                                                color = Color.Black,
                                                fontSize = scale.sp(26),
                                                fontWeight = FontWeight.Bold
                                            )
                                        }
                                    }
                                }

                                TranslationMode.TEXT_TO_SIGN -> {
                                    OutlinedTextField(
                                        value = inputText,
                                        onValueChange = { inputText = it },
                                        modifier = Modifier.fillMaxSize(),
                                        placeholder = {
                                            Text(
                                                "Enter English here",
                                                fontSize = scale.sp(22),
                                                color = Color.Gray
                                            )
                                        },
                                        colors = OutlinedTextFieldDefaults.colors(
                                            focusedBorderColor = Color(0xFF5C6BC0),
                                            unfocusedBorderColor = Color.Gray.copy(alpha = 0.3f),
                                            focusedTextColor = Color.Black,
                                            unfocusedTextColor = Color.Black,
                                            disabledTextColor = Color.Gray,
                                            focusedContainerColor = Color.Transparent,
                                            unfocusedContainerColor = Color.Transparent,
                                            disabledContainerColor = Color.Transparent
                                        ),
                                        textStyle = LocalTextStyle.current.copy(
                                            fontSize = scale.sp(26),
                                            fontWeight = FontWeight.Medium,
                                            color = Color.Black
                                        ),
                                        enabled = translationState !is TranslationState.Loading
                                    )
                                }
                            }
                        }
                    }

                    // 삭제 버튼
                    Button(
                        onClick = {
                            recognizedText = ""
                            inputText = ""
                            videoUrl = null
                            koreanText = ""
                            isRecording = false
                            showFullScreenCamera = false
                            showVideoModal = false
                            recordedVideoFile?.delete()
                            recordedVideoFile = null
                            translatorViewModel.resetState()
                        },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(scale.dp(60)),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFEEEEEE)),
                        shape = RoundedCornerShape(scale.dp(16))
                    ) {
                        Row(
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Default.Delete,
                                contentDescription = "지우기",
                                tint = Color.Gray,
                                modifier = Modifier.size(scale.dp(32))
                            )
                            Spacer(modifier = Modifier.width(scale.dp(12)))
                            Text(
                                text = "지우기",
                                fontSize = scale.sp(24),
                                color = Color.Gray,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }

                // 초기 가이드 오버레이
                AnimatedVisibility(
                    visible = showInitialGuide,
                    enter = fadeIn(),
                    exit = fadeOut()
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color.Black.copy(alpha = 0.85f))
                            .padding(scale.dp(30)),
                        contentAlignment = Alignment.Center
                    ) {
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .fillMaxHeight(0.85f),
                            colors = CardDefaults.cardColors(containerColor = Color.White),
                            shape = RoundedCornerShape(scale.dp(24))
                        ) {
                            Column(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .verticalScroll(rememberScrollState())
                                    .padding(scale.dp(32)),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(text = "👋", fontSize = scale.sp(80))
                                Spacer(modifier = Modifier.height(scale.dp(20)))
                                Text(
                                    text = "환영합니다!",
                                    fontSize = scale.sp(32),
                                    fontWeight = FontWeight.Bold,
                                    color = Color(0xFF5C6BC0)
                                )
                                Text(
                                    text = "Welcome!",
                                    fontSize = scale.sp(24),
                                    fontWeight = FontWeight.Medium,
                                    color = Color(0xFF5C6BC0).copy(alpha = 0.7f)
                                )

                                Spacer(modifier = Modifier.height(scale.dp(32)))

                                Column(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalArrangement = Arrangement.spacedBy(scale.dp(24))
                                ) {
                                    FeatureCard(
                                        icon = "👋",
                                        title = "수어 → 텍스트",
                                        titleEn = "Sign → Text",
                                        description = "카메라로 수어를 녹화하면\n영어와 한글로 번역됩니다",
                                        scale = scale
                                    )
                                    FeatureCard(
                                        icon = "💬",
                                        title = "텍스트 → 수어",
                                        titleEn = "Text → Sign",
                                        description = "영어 문장을 입력하면\n수어 영상으로 변환됩니다",
                                        scale = scale
                                    )
                                    FeatureCard(
                                        icon = "⇄",
                                        title = "모드 전환",
                                        titleEn = "Mode Switch",
                                        description = "왼쪽 하단 버튼으로\n모드를 바꿀 수 있습니다",
                                        scale = scale
                                    )
                                }

                                Spacer(modifier = Modifier.height(scale.dp(32)))

                                Button(
                                    onClick = { showInitialGuide = false },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(scale.dp(70)),
                                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF5C6BC0)),
                                    shape = RoundedCornerShape(scale.dp(16)),
                                    elevation = ButtonDefaults.buttonElevation(defaultElevation = scale.dp(8))
                                ) {
                                    Row(
                                        horizontalArrangement = Arrangement.Center,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Icon(
                                            imageVector = Icons.Default.CheckCircle,
                                            contentDescription = "확인",
                                            modifier = Modifier.size(scale.dp(32)),
                                            tint = Color.White
                                        )
                                        Spacer(modifier = Modifier.width(scale.dp(12)))
                                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                            Text(
                                                text = "확인",
                                                fontSize = scale.sp(26),
                                                fontWeight = FontWeight.Bold
                                            )
                                            Text(
                                                text = "Confirm",
                                                fontSize = scale.sp(18),
                                                fontWeight = FontWeight.Medium
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun FeatureCard(
    icon: String,
    title: String,
    titleEn: String,
    description: String,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = Color(0xFFF5F5F5)),
        shape = RoundedCornerShape(scale.dp(16))
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(scale.dp(20)),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = icon, fontSize = scale.sp(48))
            Spacer(modifier = Modifier.width(scale.dp(20)))
            Column {
                Text(
                    text = title,
                    fontSize = scale.sp(24),
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFF5C6BC0)
                )
                Text(
                    text = titleEn,
                    fontSize = scale.sp(18),
                    fontWeight = FontWeight.Medium,
                    color = Color(0xFF5C6BC0).copy(alpha = 0.7f)
                )
                Spacer(modifier = Modifier.height(scale.dp(8)))
                Text(
                    text = description,
                    fontSize = scale.sp(18),
                    color = Color.Gray,
                    lineHeight = scale.sp(24)
                )
            }
        }
    }
}

@Composable
fun DrawerMenu(
    scale: com.example.signlanguage.ui.theme.ScaledDimensions,
    isLoggedIn: Boolean,
    onLoginClick: () -> Unit = {},
    onLogoutClick: () -> Unit = {},
    onSettingsClick: () -> Unit = {},
    onGuideClick: () -> Unit = {},
    onClose: () -> Unit = {}
) {
    ModalDrawerSheet(drawerContainerColor = Color.White) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(scale.dp(20))
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = scale.dp(24)),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "메뉴",
                    fontSize = scale.sp(36),
                    color = Color.Black,
                    fontWeight = FontWeight.Bold
                )
                IconButton(onClick = onClose) {
                    Icon(
                        imageVector = Icons.Default.Close,
                        contentDescription = "닫기",
                        modifier = Modifier.size(scale.dp(36))
                    )
                }
            }

            HorizontalDivider(
                modifier = Modifier.padding(vertical = scale.dp(12)),
                thickness = scale.dp(2)
            )

            Spacer(modifier = Modifier.height(scale.dp(12)))

            NavigationDrawerItem(
                label = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(scale.dp(20))
                    ) {
                        Icon(
                            imageVector = if (isLoggedIn) Icons.Default.Logout else Icons.Default.Login,
                            contentDescription = null,
                            tint = Color(0xFF5C6BC0),
                            modifier = Modifier.size(scale.dp(40))
                        )
                        Text(
                            text = if (isLoggedIn) "로그아웃" else "로그인",
                            fontSize = scale.sp(26),
                            fontWeight = FontWeight.Bold
                        )
                    }
                },
                selected = false,
                onClick = if (isLoggedIn) onLogoutClick else onLoginClick
            )

            Spacer(modifier = Modifier.height(scale.dp(16)))

            NavigationDrawerItem(
                label = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(scale.dp(20))
                    ) {
                        Icon(
                            imageVector = Icons.Default.Settings,
                            contentDescription = null,
                            modifier = Modifier.size(scale.dp(40))
                        )
                        Text(
                            text = "설정",
                            fontSize = scale.sp(26),
                            fontWeight = FontWeight.Bold
                        )
                    }
                },
                selected = false,
                onClick = onSettingsClick
            )

            Spacer(modifier = Modifier.height(scale.dp(16)))

            NavigationDrawerItem(
                label = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(scale.dp(20))
                    ) {
                        Icon(
                            imageVector = Icons.Default.Help,
                            contentDescription = null,
                            modifier = Modifier.size(scale.dp(40))
                        )
                        Text(
                            text = "사용 가이드",
                            fontSize = scale.sp(26),
                            fontWeight = FontWeight.Bold
                        )
                    }
                },
                selected = false,
                onClick = onGuideClick
            )
        }
    }
}
