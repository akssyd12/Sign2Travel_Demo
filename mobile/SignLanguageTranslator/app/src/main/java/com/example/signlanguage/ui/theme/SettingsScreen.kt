package com.example.signlanguage.ui.settings

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.example.signlanguage.data.local.SettingsManager
import com.example.signlanguage.ui.theme.LocalUIScale
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    settingsManager: SettingsManager,
    onBackClick: () -> Unit = {}
) {
    val scale = LocalUIScale.current
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    // 설정 상태 관찰
    val currentFontSize by settingsManager.fontScale.collectAsState(initial = 1.0f)
    val notificationEnabled by settingsManager.notificationEnabled.collectAsState(initial = true)
    val soundEnabled by settingsManager.soundEnabled.collectAsState(initial = true)
    val vibrationEnabled by settingsManager.vibrationEnabled.collectAsState(initial = false)

    // ✅ 권한 상태 (카메라만)
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        )
    }

    // ✅ 주기적으로 권한 상태 업데이트 (카메라만)
    LaunchedEffect(Unit) {
        while (true) {
            hasCameraPermission = ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED

            delay(1000) // 1초마다 확인
        }
    }

    val scrollState = rememberScrollState()

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = "설정",
                        fontSize = scale.sp(28),
                        fontWeight = FontWeight.Bold
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onBackClick) {
                        Icon(
                            imageVector = Icons.Default.ArrowBack,
                            contentDescription = "뒤로가기",
                            tint = Color.White,
                            modifier = Modifier.size(scale.dp(32))
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF5C6BC0)
                )
            )
        }
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .background(Color(0xFFF5F5F5))
                .verticalScroll(scrollState)
                .padding(scale.dp(24)),
            verticalArrangement = Arrangement.spacedBy(scale.dp(20))
        ) {
            // ✅ 권한 설정 카드 (카메라만)
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color.White),
                shape = RoundedCornerShape(scale.dp(16))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(scale.dp(24))
                ) {
                    Text(
                        text = "권한 설정",
                        fontSize = scale.sp(26),
                        fontWeight = FontWeight.Bold,
                        color = Color.Black
                    )

                    Spacer(modifier = Modifier.height(scale.dp(20)))

                    // 카메라 권한
                    PermissionItem(
                        icon = Icons.Default.Videocam,
                        title = "카메라",
                        subtitle = "수어 영상 녹화에 필요",
                        isGranted = hasCameraPermission,
                        onClick = { openAppSettings(context) },
                        scale = scale
                    )

                    // 안내 메시지 (카메라만)
                    if (!hasCameraPermission) {
                        Spacer(modifier = Modifier.height(scale.dp(16)))

                        Card(
                            colors = CardDefaults.cardColors(containerColor = Color(0xFFFFF3E0)),
                            shape = RoundedCornerShape(scale.dp(12))
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(scale.dp(16)),
                                verticalAlignment = Alignment.Top
                            ) {
                                Icon(
                                    imageVector = Icons.Default.Info,
                                    contentDescription = null,
                                    tint = Color(0xFFFF9800),
                                    modifier = Modifier.size(scale.dp(24))
                                )
                                Spacer(modifier = Modifier.width(scale.dp(12)))
                                Text(
                                    text = "권한을 탭하면 설정 화면으로 이동합니다.\n설정 → 권한에서 카메라를 허용해주세요.",
                                    fontSize = scale.sp(16),
                                    color = Color(0xFF5D4037),
                                    lineHeight = scale.sp(22)
                                )
                            }
                        }
                    }
                }
            }

            // 화면 설정
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color.White),
                shape = RoundedCornerShape(scale.dp(16))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(scale.dp(24))
                ) {
                    Text(
                        text = "화면 설정",
                        fontSize = scale.sp(26),
                        fontWeight = FontWeight.Bold,
                        color = Color.Black
                    )

                    Spacer(modifier = Modifier.height(scale.dp(20)))

                    FontSizeControl(
                        currentSize = currentFontSize,
                        onSizeChange = { newSize ->
                            scope.launch { settingsManager.saveFontScale(newSize) }
                        },
                        scale = scale
                    )
                }
            }

            // 알림 설정
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color.White),
                shape = RoundedCornerShape(scale.dp(16))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(scale.dp(24))
                ) {
                    Text(
                        text = "알림 설정",
                        fontSize = scale.sp(26),
                        fontWeight = FontWeight.Bold,
                        color = Color.Black
                    )

                    Spacer(modifier = Modifier.height(scale.dp(20)))

                    SettingItem(
                        icon = Icons.Default.Notifications,
                        title = "알림",
                        subtitle = "번역 완료 알림",
                        isChecked = notificationEnabled,
                        onCheckedChange = { enabled ->
                            scope.launch { settingsManager.saveNotificationEnabled(enabled) }
                        },
                        scale = scale
                    )

                    Divider(
                        modifier = Modifier.padding(vertical = scale.dp(16)),
                        color = Color.LightGray
                    )

                    SettingItem(
                        icon = Icons.Default.VolumeUp,
                        title = "소리",
                        subtitle = "알림음 재생",
                        isChecked = soundEnabled,
                        onCheckedChange = { enabled ->
                            scope.launch { settingsManager.saveSoundEnabled(enabled) }
                        },
                        scale = scale
                    )

                    Divider(
                        modifier = Modifier.padding(vertical = scale.dp(16)),
                        color = Color.LightGray
                    )

                    SettingItem(
                        icon = Icons.Default.Vibration,
                        title = "진동",
                        subtitle = "알림 시 진동",
                        isChecked = vibrationEnabled,
                        onCheckedChange = { enabled ->
                            scope.launch { settingsManager.saveVibrationEnabled(enabled) }
                        },
                        scale = scale
                    )
                }
            }

            // 앱 정보
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color.White),
                shape = RoundedCornerShape(scale.dp(16))
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(scale.dp(24))
                ) {
                    Text(
                        text = "앱 정보",
                        fontSize = scale.sp(26),
                        fontWeight = FontWeight.Bold,
                        color = Color.Black
                    )

                    Spacer(modifier = Modifier.height(scale.dp(20)))

                    InfoItem(
                        icon = Icons.Default.Info,
                        label = "버전",
                        value = "1.0.0",
                        scale = scale
                    )

                    Divider(
                        modifier = Modifier.padding(vertical = scale.dp(16)),
                        color = Color.LightGray
                    )

                    InfoItem(
                        icon = Icons.Default.Code,
                        label = "개발자",
                        value = "Sign2Travel Team",
                        scale = scale
                    )

                    Divider(
                        modifier = Modifier.padding(vertical = scale.dp(16)),
                        color = Color.LightGray
                    )

                    InfoItem(
                        icon = Icons.Default.Email,
                        label = "문의",
                        value = "support@sign2travel.com",
                        scale = scale
                    )
                }
            }

            Spacer(modifier = Modifier.height(scale.dp(32)))
        }
    }
}

@Composable
private fun PermissionItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    subtitle: String,
    isGranted: Boolean,
    onClick: () -> Unit,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(vertical = scale.dp(8)),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            modifier = Modifier.weight(1f),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (isGranted) Color(0xFF4CAF50) else Color(0xFFE57373),
                modifier = Modifier.size(scale.dp(32))
            )
            Spacer(modifier = Modifier.width(scale.dp(16)))
            Column {
                Text(
                    text = title,
                    fontSize = scale.sp(22),
                    fontWeight = FontWeight.Medium,
                    color = Color.Black
                )
                Text(
                    text = subtitle,
                    fontSize = scale.sp(18),
                    color = Color.Gray
                )
            }
        }

        Card(
            colors = CardDefaults.cardColors(
                containerColor = if (isGranted) Color(0xFFE8F5E9) else Color(0xFFFFEBEE)
            ),
            shape = RoundedCornerShape(scale.dp(20))
        ) {
            Text(
                text = if (isGranted) "✓ 허용됨" else "✗ 거부됨",
                fontSize = scale.sp(16),
                fontWeight = FontWeight.Bold,
                color = if (isGranted) Color(0xFF4CAF50) else Color(0xFFE57373),
                modifier = Modifier.padding(
                    horizontal = scale.dp(12),
                    vertical = scale.dp(6)
                )
            )
        }
    }
}

private fun openAppSettings(context: Context) {
    val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
        data = Uri.fromParts("package", context.packageName, null)
        flags = Intent.FLAG_ACTIVITY_NEW_TASK
    }
    context.startActivity(intent)
}

@Composable
private fun FontSizeControl(
    currentSize: Float,
    onSizeChange: (Float) -> Unit,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Default.TextFields,
                    contentDescription = null,
                    tint = Color(0xFF5C6BC0),
                    modifier = Modifier.size(scale.dp(28))
                )
                Spacer(modifier = Modifier.width(scale.dp(16)))
                Column {
                    Text(
                        text = "글자 크기",
                        fontSize = scale.sp(22),
                        fontWeight = FontWeight.Medium,
                        color = Color.Black
                    )
                    Text(
                        text = when {
                            currentSize < 0.9f -> "작게"
                            currentSize > 1.1f -> "크게"
                            else -> "보통"
                        },
                        fontSize = scale.sp(18),
                        color = Color.Gray
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(scale.dp(16)))

        Slider(
            value = currentSize,
            onValueChange = onSizeChange,
            valueRange = 0.8f..1.4f,
            steps = 5,
            colors = SliderDefaults.colors(
                thumbColor = Color(0xFF5C6BC0),
                activeTrackColor = Color(0xFF5C6BC0),
                inactiveTrackColor = Color.LightGray
            )
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(text = "작게", fontSize = scale.sp(16), color = Color.Gray)
            Text(text = "보통", fontSize = scale.sp(16), color = Color.Gray)
            Text(text = "크게", fontSize = scale.sp(16), color = Color.Gray)
        }
    }
}

@Composable
private fun SettingItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    subtitle: String,
    isChecked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            modifier = Modifier.weight(1f),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = Color(0xFF5C6BC0),
                modifier = Modifier.size(scale.dp(28))
            )
            Spacer(modifier = Modifier.width(scale.dp(16)))
            Column {
                Text(
                    text = title,
                    fontSize = scale.sp(22),
                    fontWeight = FontWeight.Medium,
                    color = Color.Black
                )
                Text(
                    text = subtitle,
                    fontSize = scale.sp(18),
                    color = Color.Gray
                )
            }
        }
        Switch(
            checked = isChecked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.White,
                checkedTrackColor = Color(0xFF5C6BC0),
                uncheckedThumbColor = Color.White,
                uncheckedTrackColor = Color.LightGray
            )
        )
    }
}

@Composable
private fun InfoItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    value: String,
    scale: com.example.signlanguage.ui.theme.ScaledDimensions
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = Color(0xFF5C6BC0),
                modifier = Modifier.size(scale.dp(28))
            )
            Spacer(modifier = Modifier.width(scale.dp(16)))
            Text(
                text = label,
                fontSize = scale.sp(22),
                fontWeight = FontWeight.Medium,
                color = Color.Black
            )
        }
        Text(
            text = value,
            fontSize = scale.sp(20),
            color = Color.Gray
        )
    }
}
