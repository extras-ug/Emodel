package com.elijah.ai

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.ArrowUpward
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val AppBlack = Color(0xFF101010)
private val Panel = Color(0xFF1B1B1B)
private val Raised = Color(0xFF252525)
private val Border = Color(0xFF383838)
private val MainText = Color(0xFFF3F3F3)
private val Muted = Color(0xFF999999)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ElijahAiScreen(modifier: Modifier = Modifier) {
    var prompt by remember { mutableStateOf("") }
    var drawerOpen by remember { mutableStateOf(false) }
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()

    MaterialTheme(
        colorScheme = darkColorScheme(
            background = AppBlack,
            surface = Panel,
            onBackground = MainText,
            onSurface = MainText,
            primary = MainText
        )
    ) {
        ModalNavigationDrawer(
            drawerState = drawerState,
            drawerContent = {
                ModalDrawerSheet(
                    drawerContainerColor = Color(0xFF151515),
                    drawerContentColor = MainText
                ) {
                    Text("✦  ELIJAH AI", modifier = Modifier.padding(22.dp),
                        fontSize = 19.sp, fontWeight = FontWeight.Bold)
                    NavigationDrawerItem(
                        label = { Text("New thread") },
                        selected = true,
                        onClick = { prompt = ""; scope.launch { drawerState.close() } },
                        icon = { Icon(Icons.Default.Add, null) }
                    )
                    listOf("Discover", "Library", "Spaces").forEach {
                        NavigationDrawerItem(
                            label = { Text(it) },
                            selected = false,
                            onClick = { scope.launch { drawerState.close() } },
                            icon = { Icon(Icons.Default.Search, null) }
                        )
                    }
                    Spacer(Modifier.weight(1f))
                    Text("Elijah AI Studio", color = Muted,
                        modifier = Modifier.padding(20.dp))
                }
            }
        ) {
            Scaffold(
                containerColor = AppBlack,
                topBar = {
                    TopAppBar(
                        title = { Text("Elijah AI", fontWeight = FontWeight.SemiBold, fontSize = 17.sp) },
                        navigationIcon = {
                            IconButton(onClick = { scope.launch { drawerState.open() } }) {
                                Icon(Icons.Default.Menu, contentDescription = "Menu", tint = MainText)
                            }
                        },
                        actions = {
                            IconButton(onClick = { prompt = "" }) {
                                Icon(Icons.Default.Add, contentDescription = "New chat", tint = MainText)
                            }
                        },
                        colors = TopAppBarDefaults.topAppBarColors(containerColor = AppBlack)
                    )
                },
                bottomBar = {
                    Text(
                        "Elijah AI can make mistakes. Check important information.",
                        color = Color(0xFF686868), fontSize = 10.sp,
                        modifier = Modifier.fillMaxWidth().background(AppBlack)
                            .padding(bottom = 12.dp, top = 4.dp),
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center
                    )
                }
            ) { padding ->
                Column(
                    modifier = modifier.fillMaxSize().padding(padding)
                        .background(AppBlack).padding(horizontal = 18.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Spacer(Modifier.weight(1f))
                    Text("Where should we start?", color = MainText,
                        fontSize = 27.sp, fontWeight = FontWeight.Bold,
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center)
                    Spacer(Modifier.height(10.dp))
                    Text("Ask anything. Explore ideas. Build something meaningful.",
                        color = Muted, fontSize = 13.sp,
                        textAlign = androidx.compose.ui.text.style.TextAlign.Center)
                    Spacer(Modifier.height(26.dp))

                    Surface(
                        color = Panel,
                        shape = RoundedCornerShape(20.dp),
                        border = BorderStroke(1.dp, Border),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(Modifier.padding(13.dp)) {
                            TextField(
                                value = prompt,
                                onValueChange = { prompt = it },
                                placeholder = { Text("Ask a follow-up or start a new search...", color = Muted) },
                                modifier = Modifier.fillMaxWidth().heightIn(min = 90.dp, max = 150.dp),
                                colors = TextFieldDefaults.colors(
                                    focusedContainerColor = Color.Transparent,
                                    unfocusedContainerColor = Color.Transparent,
                                    focusedIndicatorColor = Color.Transparent,
                                    unfocusedIndicatorColor = Color.Transparent,
                                    focusedTextColor = MainText,
                                    unfocusedTextColor = MainText,
                                    cursorColor = MainText
                                )
                            )
                            Spacer(Modifier.height(8.dp))
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                TextButton(onClick = { }) {
                                    Icon(Icons.Default.Add, null, tint = Muted, modifier = Modifier.size(17.dp))
                                    Spacer(Modifier.width(4.dp))
                                    Text("Attach", color = Muted, fontSize = 12.sp)
                                }
                                Spacer(Modifier.weight(1f))
                                Icon(Icons.Default.Tune, contentDescription = "Focus options",
                                    tint = Muted, modifier = Modifier.padding(end = 12.dp))
                                FilledIconButton(
                                    onClick = { /* UI preview only: no AI action */ },
                                    enabled = prompt.isNotBlank(),
                                    colors = IconButtonDefaults.filledIconButtonColors(
                                        containerColor = Color(0xFFEDEDED),
                                        contentColor = Color(0xFF111111),
                                        disabledContainerColor = Color(0xFF555555)
                                    ),
                                    modifier = Modifier.size(38.dp)
                                ) {
                                    Icon(Icons.Default.ArrowUpward, contentDescription = "Send")
                                }
                            }
                        }
                    }

                    Spacer(Modifier.height(15.dp))
                    val suggestions = listOf(
                        "Explain a complex topic",
                        "Help me write code",
                        "Compare options",
                        "Explore an idea"
                    )
                    suggestions.chunked(2).forEach { pair ->
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            pair.forEach { suggestion ->
                                Surface(
                                    color = Panel,
                                    shape = RoundedCornerShape(18.dp),
                                    border = BorderStroke(1.dp, Border),
                                    modifier = Modifier.weight(1f).padding(vertical = 4.dp)
                                        .clickable { prompt = suggestion }
                                ) {
                                    Text(suggestion, color = Color.LightGray, fontSize = 12.sp,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 13.dp))
                                }
                            }
                        }
                    }
                    Spacer(Modifier.weight(1.2f))
                }
            }
        }
    }
}
